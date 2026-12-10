"""单进程自测：把测试图显示成窗口，再按窗口标题捕获并实时定位名字框。

这一步同时验证：窗口查找 → 截屏 → OCR → 名字框定位 → 跟踪 ID → 标注输出。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capture import ScreenCapture  # noqa: E402
from src.nameplate import NameplateLocator  # noqa: E402
from src.ocr_engine import load_engine_from_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="窗口捕获 + 实时名字框定位自测")
    parser.add_argument("--image", default=str(ROOT / "assets/test_scene.png"))
    parser.add_argument("--title", default="VRChat Demo")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--save", default=str(ROOT / "out" / "demo_frame.png"))
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"无法读取: {args.image}")
        return 1
    scale = args.width / image.shape[1]
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    cv2.namedWindow(args.title, cv2.WINDOW_NORMAL)
    cv2.moveWindow(args.title, 0, 0)
    cv2.resizeWindow(args.title, image.shape[1], image.shape[0])
    cv2.imshow(args.title, image)
    cv2.waitKey(300)
    try:  # 置顶，避免被其它窗口遮挡导致截到别的画面
        import win32con
        import win32gui

        hwnd = win32gui.FindWindow(None, args.title)
        if hwnd:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
    except Exception as exc:
        print(f"[warn] 置顶窗口失败: {exc}")
    cv2.waitKey(300)

    with open(ROOT / "config.yaml", "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    engine = load_engine_from_config(cfg)
    locator = NameplateLocator(cfg.get("nameplate"))
    print(f"[init] 设备: {engine.device_note}")

    with ScreenCapture(window_title=args.title) as cap:
        print(f"[capture] 窗口区域 {cap.region.as_tuple()}")
        frame = cap.grab()
        det = engine.detect(frame)
        cands = locator.geometry_filter(det)
        boxes = engine.recognize(frame, cands, max_crops=24) if cands else []
        plates = locator.finalize(boxes, frame)
        print(f"[result] 文本候选 {len(cands)} → 名字框 {len(plates)}")
        for p in plates:
            print("   ", p.to_dict())

        # 再跑若干帧，验证跟踪 ID 稳定
        t0 = time.perf_counter()
        for _ in range(args.frames):
            frame = cap.grab()
            det = engine.detect(frame)
            cands = locator.geometry_filter(det)
            boxes = engine.recognize(frame, cands, max_crops=24) if cands else []
            plates = locator.finalize(boxes, frame)
        elapsed = time.perf_counter() - t0
        print(f"[perf] {args.frames} 帧 / {elapsed:.2f}s = {args.frames / elapsed:.1f} fps")

        canvas = frame.copy()
        for p in plates:
            x, y, w, h = (int(round(v)) for v in p.rect)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)
        print(f"[save] {out.resolve()}")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
