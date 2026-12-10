"""通过 VRChat OSC 控制移动与视角（UDP → 127.0.0.1:9000）。

VRChat 的 `/input/*` 参数是**锁存**的：发过 0.7 就一直转，直到再发 0。
所以这里所有动作都成对出现（发值 → 保持 → 归零），并且有一个看门狗线程兜底归零，
避免程序异常退出后角色一直往前走。

用到的地址：
  /input/LookHorizontal   float -1..1  左右转视角
  /input/LookVertical     float -1..1  上下看
  /input/Vertical         float -1..1  前后（-1 后退 / 1 前进）
  /input/Horizontal       float -1..1  左右平移
"""

from __future__ import annotations

import atexit
import math
import socket
import struct
import threading
import time

__all__ = ["OscClient", "OscInputController"]

ADDR_LOOK_H = "/input/LookHorizontal"
ADDR_LOOK_V = "/input/LookVertical"
ADDR_VERTICAL = "/input/Vertical"
ADDR_HORIZONTAL = "/input/Horizontal"


def _osc_string(text: str) -> bytes:
    data = text.encode("utf-8") + b"\x00"
    return data + b"\x00" * ((-len(data)) % 4)


class OscClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host = host
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sent = 0

    def send(self, address: str, *args: float | int | str) -> None:
        tags = ","
        payload = b""
        for arg in args:
            if isinstance(arg, str):
                tags += "s"
                payload += _osc_string(arg)
            elif isinstance(arg, int):
                tags += "i"
                payload += struct.pack(">i", arg)
            else:
                tags += "f"
                payload += struct.pack(">f", float(arg))
        message = _osc_string(address) + _osc_string(tags) + payload
        try:
            self._sock.sendto(message, (self.host, self.port))
            self.sent += 1
        except OSError:
            pass

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class OscInputController:
    """和 InputController 同一套接口，但走 OSC，因此不需要窗口在前台。"""

    def __init__(
        self,
        port: int = 9000,
        enabled: bool = True,
        turn_deg_per_sec: float = 190.0,
        look_vertical_deg_per_sec: float = 110.0,
        look_sign: float = 1.0,
        watchdog_s: float = 0.8,
    ) -> None:
        self.client = OscClient(port=port)
        self.enabled = bool(enabled)
        self.look_sign = 1.0 if look_sign >= 0 else -1.0  # +1 = 正值向右转
        self.turn_rate = max(10.0, float(turn_deg_per_sec))
        self.pitch_rate = max(10.0, float(look_vertical_deg_per_sec))
        self.watchdog_s = float(watchdog_s)
        self._state = {ADDR_LOOK_H: 0.0, ADDR_LOOK_V: 0.0, ADDR_VERTICAL: 0.0, ADDR_HORIZONTAL: 0.0}
        self._lock = threading.Lock()
        self._pulse_lock = threading.Lock()
        self._last_cmd = 0.0
        self._hold_until = 0.0
        self._follow_move_until = 0.0
        self._generation = 0
        self._stop = threading.Event()
        self.stop_check = None
        self.notes: list[str] = []
        if self.enabled:
            self._thread = threading.Thread(target=self._watchdog, daemon=True)
            self._thread.start()
            atexit.register(self.release_all)

    # ---------- 与 InputController 对齐的接口 ----------
    def focus(self) -> bool:
        return True  # OSC 不看窗口

    def is_foreground(self) -> bool:
        return True

    def key_down(self, name: str) -> None:
        self._key(name, True)

    def key_up(self, name: str) -> None:
        self._key(name, False)

    def move_mouse(self, dx: float, dy: float) -> None:
        """把"鼠标位移"折算成转角（兼容鼠标控制器的接口）。"""
        self.rotate(dx * 0.35)
        self.pitch(dy * 0.35)

    def rotate(self, degrees: float) -> None:
        """转视角：正数向右转。

        实测（双向模板匹配，0.20s 脉冲位移 ±740px 对称）：`LookHorizontal = +1.0`
        向右转、-1.0 向左转，全速约 190°/s；0.12s 以下的脉冲受平滑影响不可靠。
        """
        commanded = self.estimate_rotation(degrees)
        if not self.enabled or not commanded:
            return
        self._pulse(ADDR_LOOK_H, math.copysign(1.0, commanded) * self.look_sign, abs(commanded) / self.turn_rate)

    def estimate_rotation(self, degrees: float) -> float:
        """给出按已校准转速和脉冲时长估计的水平转角。"""
        if abs(degrees) < 5.0:
            return 0.0
        # 实测：VRChat 只认满幅 1.0，且 <0.15s 的脉冲直接忽略 —— 只能"满幅 + 控时长"
        seconds = max(0.15, min(1.2, abs(degrees) / self.turn_rate))
        return math.copysign(seconds * self.turn_rate, degrees)

    def pitch(self, degrees: float) -> None:
        """上下看：正数向下。"""
        if not self.enabled or abs(degrees) < 0.5:
            return
        seconds = min(1.5, abs(degrees) / self.pitch_rate)
        self._pulse(ADDR_LOOK_V, -1.0 if degrees > 0 else 1.0, max(0.06, seconds))

    def tap(self, name: str, duration: float = 0.15) -> None:
        """按一下移动键（用模拟量保持 duration 秒）。"""
        key = name.upper()
        mapping = {
            "W": (ADDR_VERTICAL, 1.0),
            "S": (ADDR_VERTICAL, -1.0),
            "D": (ADDR_HORIZONTAL, 1.0),
            "A": (ADDR_HORIZONTAL, -1.0),
        }
        if key not in mapping:
            return
        address, value = mapping[key]
        self._pulse(address, value, max(0.05, float(duration)))

    def sustain_follow_move(self, key: str | None, seconds: float = 0.5) -> None:
        """Renew a forward/backward input while visual tracking continues."""
        with self._lock:
            if key is None or not self.enabled or (self.stop_check and self.stop_check()):
                self._stop_follow_move()
                return
            value = {"W": 1.0, "S": -1.0}[key]
            now = time.perf_counter()
            if not self._follow_move_until or self._state[ADDR_VERTICAL] != value:
                self._state[ADDR_VERTICAL] = value
                self.client.send(ADDR_VERTICAL, value)
            self._last_cmd = now
            self._follow_move_until = now + min(0.5, seconds)

    def _stop_follow_move(self) -> None:
        if self._follow_move_until:
            self._follow_move_until = 0.0
            self._state[ADDR_VERTICAL] = 0.0
            self.client.send(ADDR_VERTICAL, 0.0)

    def release_all(self) -> None:
        with self._lock:
            self._generation += 1
            self._hold_until = 0.0
            self._follow_move_until = 0.0
            for address in self._state:
                self._state[address] = 0.0
                self.client.send(address, 0.0)

    # ---------- 内部 ----------
    def _key(self, name: str, down: bool) -> None:
        key = name.upper()
        if not down:
            self.release_all()
            return
        mapping = {"W": (ADDR_VERTICAL, 1.0), "S": (ADDR_VERTICAL, -1.0),
                   "D": (ADDR_HORIZONTAL, 1.0), "A": (ADDR_HORIZONTAL, -1.0)}
        if key in mapping:
            address, value = mapping[key]
            self._pulse(address, value, 0.3)

    def _pulse(self, address: str, value: float, seconds: float, speed: float = 1.0) -> None:
        if not self.enabled:
            return
        value = max(-1.0, min(1.0, value * speed)) if speed != 1.0 else max(-1.0, min(1.0, value))
        with self._pulse_lock:
            with self._lock:
                if self.stop_check and self.stop_check():
                    return
                if address == ADDR_VERTICAL:
                    self._follow_move_until = 0.0
                generation = self._generation
                self._state[address] = value
                self._last_cmd = time.perf_counter()
                end = self._last_cmd + seconds
                self._hold_until = end
                self.client.send(address, value)
            # 保持期间每 60ms 重发一次。检查与发送共用锁，急停归零后旧脉冲无法再发。
            while True:
                time.sleep(min(0.06, max(0.0, end - time.perf_counter())))
                with self._lock:
                    if generation != self._generation:
                        return
                    if time.perf_counter() >= end or (self.stop_check and self.stop_check()):
                        self._state[address] = 0.0
                        self._hold_until = 0.0
                        self.client.send(address, 0.0)
                        return
                    self.client.send(address, value)

    def _watchdog(self) -> None:
        while not self._stop.wait(0.05):
            with self._lock:
                now = time.perf_counter()
                if self._follow_move_until:
                    if now >= self._follow_move_until or (self.stop_check and self.stop_check()):
                        self._stop_follow_move()
                    else:
                        self.client.send(ADDR_VERTICAL, self._state[ADDR_VERTICAL])
                expired = self._hold_until > 0 and now > self._hold_until + 0.3
                idle = self._hold_until == 0 and not self._follow_move_until and now - self._last_cmd > self.watchdog_s
                pending = [addr for addr, value in self._state.items() if value != 0.0]
                if (expired or idle) and pending:
                    self._generation += 1
                    for address in pending:
                        self._state[address] = 0.0
                        self.client.send(address, 0.0)
                    self._hold_until = 0.0
                    self._follow_move_until = 0.0
