"""校准 VRChat OSC 视角：测转向符号、最小可用脉冲、转速。

VRChat 的 `/input/LookHorizontal` 实测特征（本机）：
  * 只认满幅 1.0，`0.19` / `0.5` 这种小数值完全不响应；
  * 脉冲短于约 0.15s 被平滑吃掉，也不动；
  * 满速约 190°/s，所以单次最小可执行转角 ≈ 29°。

用法：
    python tools/osc_probe.py            # 测一次，自动转回
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capture import ScreenCapture  # noqa: E402
from src.osc_control import ADDR_LOOK_H, OscClient  # noqa: E402


def pulse(osc: OscClient, value: float, seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        osc.send(ADDR_LOOK_H, value)
        time.sleep(0.02)
    osc.send(ADDR_LOOK_H, 0.0)
    time.sleep(0.45)


def locate(before: np.ndarray, after: np.ndarray) -> tuple[int, float]:
    h, w = before.shape[:2]
    size = 300
    x0, y0 = w // 2 - size // 2, h // 2 - size // 2
    patch = before[y0 : y0 + size, x0 : x0 + size]
    result = cv2.matchTemplate(after, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    return loc[0] - x0, float(score)


def main() -> int:
    parser = argparse.ArgumentParser(description="OSC 视角校准")
    parser.add_argument("--window", default="VRChat")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--hold", type=float, default=0.20, help="测试脉冲时长")
    parser.add_argument("--fov", type=float, default=90.0)
    args = parser.parse_args()

    cap = ScreenCapture(window_title=args.window)
    osc = OscClient(port=args.port)
    circle = cap.region.width < cap.region.height
    width = cap.region.width
    focal = (width / 2.0) / math.tan(math.radians(args.fov / 2.0))
    print(f"[init] 区域 {cap.region.as_tuple()} | OSC :{args.port} | 脉冲 {args.hold}s | FOV {args.fov}°")

    try:
        a = cap.grab()
        pulse(osc, 1.0, args.hold)
        b = cap.grab()
        dx, score = locate(a, b)
        deg = math.degrees(math.atan2(dx, focal))
        rate = abs(deg) / args.hold
        print(f"[+1.0] dx={dx:+5d}px 匹配度={score:.2f} ≈ {deg:+.1f}°")
        if abs(deg) < 3:
            print("[结论] 没转动：确认 VRChat 里 OSC 已启用，且脉冲时长 ≥0.15s、值为满幅 1.0")
        else:
            sign = 1 if dx < 0 else -1  # 画面左移 = 视角右转
            print(f"[结论] 转速约 {rate:.0f}°/s，建议 turn_deg_per_sec: {_round5(rate)}")
            print(f"[结论] look_sign: {sign}（正值向右转）")
        # 转回来
        pulse(osc, -1.0, args.hold)
        back_dx, back_score = locate(a, cap.grab())
        print(f"[restore] 残余 dx={back_dx:+5d}px 匹配度={back_score:.2f}")
        if circle:
            print("[提示] 采集区域是竖屏，FOV 换算可能不准，仅作参考")
    finally:
        osc.send(ADDR_LOOK_H, 0.0)
        osc.close()
        cap.close()
    return 0


def _round5(value: float) -> int:
    return int(round(value / 5.0) * 5)


if __name__ == "__main__":
    sys.exit(main())
