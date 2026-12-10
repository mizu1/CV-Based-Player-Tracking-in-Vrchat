"""鼠标/键盘输入注入（Win32），用于转视角和走固定路线。

安全约定：
  * 默认 enabled=False，只做"计划"不下发；必须显式 --live 才会真的操作角色。
  * 所有按键都有 release_all()，异常/中断时一定会松键。
  * 只在目标窗口是前台时下发；窗口失焦立即停止。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

try:
    import win32api
    import win32con
    import win32gui
except ImportError:  # 非 Windows 环境只保留空实现
    win32api = win32con = win32gui = None  # type: ignore[assignment]

__all__ = ["InputController", "Key", "emergency_stop_pressed"]

STOP_VK = 0x79  # F10：随时按一下即可停止跟随


def emergency_stop_pressed(vk: int = STOP_VK) -> bool:
    """轮询急停键（不需要另开线程，一次 GetAsyncKeyState 约 1µs）。"""
    if win32api is None:
        return False
    try:
        return bool(win32api.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False

VK = {
    "W": 0x57,
    "A": 0x41,
    "S": 0x53,
    "D": 0x44,
    "SHIFT": 0x10,
    "SPACE": 0x20,
    "ESC": 0x1B,
    "1": 0x31,
    "2": 0x32,
}


@dataclass
class Key:
    code: int


class InputController:
    def __init__(
        self,
        window_title: str = "VRChat",
        enabled: bool = False,
        deg_per_px: float = 0.5,
    ) -> None:
        self.window_title = window_title
        self.enabled = enabled
        self.deg_per_px = max(0.05, float(deg_per_px))
        self._hwnd: int | None = None
        self._held: set[int] = set()
        self.notes: list[str] = []

    # ---------- 窗口 ----------
    def focus(self) -> bool:
        if win32gui is None:
            return False
        if not self.window_title:  # 未指定窗口（整屏模式）时假定已在前台
            return True
        self._hwnd = win32gui.FindWindow(None, self.window_title) or self._find_by_substr()
        if not self._hwnd:
            return False
        if not self.is_foreground():
            try:
                win32gui.ShowWindow(self._hwnd, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(self._hwnd)
                time.sleep(0.2)
            except Exception as exc:
                self.notes.append(f"置顶窗口失败: {exc}")
                return False
        return self.is_foreground()

    def _find_by_substr(self) -> int | None:
        found: list[int] = []

        def _enum(hwnd, _):
            if win32gui.IsWindowVisible(hwnd) and self.window_title.lower() in win32gui.GetWindowText(hwnd).lower():
                found.append(hwnd)
            return True

        win32gui.EnumWindows(_enum, None)
        return found[0] if found else None

    def is_foreground(self) -> bool:
        if win32gui is None or not self._hwnd:
            return False
        return win32gui.GetForegroundWindow() == self._hwnd

    # ---------- 动作 ----------
    def move_mouse(self, dx: float, dy: float) -> None:
        """相对移动鼠标（游戏里的转视角）。"""
        if not self.enabled or win32api is None:
            return
        if not self.is_foreground():
            return
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(round(dx)), int(round(dy)), 0, 0)

    def rotate(self, degrees: float) -> None:
        """转视角：正数向右转。"""
        self.move_mouse(degrees / self.deg_per_px, 0.0)

    def pitch(self, degrees: float) -> None:
        """上下看：正数向下。"""
        self.move_mouse(0.0, degrees / self.deg_per_px)

    def key_down(self, name: str) -> None:
        if not self.enabled or win32api is None or not self.is_foreground():
            return
        code = VK[name]
        if code in self._held:
            return
        win32api.keybd_event(code, 0, 0, 0)
        self._held.add(code)

    def key_up(self, name: str) -> None:
        if win32api is None:
            return
        code = VK[name]
        if code not in self._held:
            return
        win32api.keybd_event(code, 0, win32con.KEYEVENTF_KEYUP, 0)
        self._held.discard(code)

    def tap(self, name: str, duration: float = 0.15) -> None:
        self.key_down(name)
        time.sleep(max(0.01, duration))
        self.key_up(name)

    def release_all(self) -> None:
        for code in list(self._held):
            try:
                win32api.keybd_event(code, 0, win32con.KEYEVENTF_KEYUP, 0)
            except Exception:
                pass
        self._held.clear()
