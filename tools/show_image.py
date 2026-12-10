"""把图片显示成窗口，用于在真机上验证“按窗口捕获 + 实时定位”链路。

先运行本脚本，再另开一个终端运行：
    python run_realtime.py --window "VRChat Demo" --max-frames 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="用窗口显示图片，模拟 VRChat 画面")
    parser.add_argument("image", nargs="?", default=str(ROOT / "assets/test_scene.png"))
    parser.add_argument("--title", default="VRChat Demo")
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"无法读取: {args.image}")
        return 1
    scale = args.width / img.shape[1]
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    cv2.namedWindow(args.title, cv2.WINDOW_NORMAL)
    cv2.moveWindow(args.title, 0, 0)
    cv2.resizeWindow(args.title, img.shape[1], img.shape[0])
    cv2.imshow(args.title, img)
    print(f"窗口 {args.title!r} 已打开，尺寸 {img.shape[1]}x{img.shape[0]}，按任意键退出", flush=True)

    while True:
        key = cv2.waitKey(200) & 0xFF
        if key != 255:
            break
        if cv2.getWindowProperty(args.title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
