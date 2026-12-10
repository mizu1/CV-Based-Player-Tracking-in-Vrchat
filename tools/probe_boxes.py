"""临时探针：笔画宽度/字高比 + 框内背景均匀度。"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capture import ScreenCapture  # noqa: E402
from src.nameplate import NameplateLocator  # noqa: E402
from src.ocr_engine import OCREngine  # noqa: E402


def stroke_ratio(frame, box):
    """用距离变换估笔画半宽，返回 (2*半宽/字高, 框内背景标准差)。"""
    x, y, w, h = box.rect
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(frame.shape[1], int(x + w)), min(frame.shape[0], int(y + h))
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if gray.size == 0 or gray.shape[0] < 4 or gray.shape[1] < 4:
        return None
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    lo, hi = np.percentile(gray, 10), np.percentile(gray, 95)
    if hi - lo < 8:
        return None
    mask = (gray > (lo + 0.55 * (hi - lo))).astype(np.uint8)
    if mask.sum() < 12:
        return None
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    core = dist[mask > 0]
    core = core[core > 0]
    if core.size < 10:
        return None
    half = float(np.percentile(core, 75))
    bg = gray[mask == 0]
    return {
        "stroke": round(2 * half / max(gray.shape[0], 1), 3),
        "ink": round(float(mask.mean()), 2),
        "bg_std": round(float(bg.std()) if bg.size else 0.0, 1),
    }


def main():
    eng = OCREngine(det_max_side=1536)
    loc = NameplateLocator({})
    for shot in range(2):
        with ScreenCapture(window_title="VRChat") as cap:
            frame = cap.grab()
        if shot == 0:
            cv2.imwrite(str(ROOT / "out" / "probe_frame.png"), frame)
        loc.set_frame(frame)
        boxes = eng.recognize(frame, loc.geometry_filter(eng.detect(frame)), max_crops=40)
        boxes = [b for b in boxes if b.score >= 0.5 and b.text]
        boxes.sort(key=lambda b: (b.rect[1], b.rect[0]))
        print(f"\n=== 第 {shot + 1} 帧：候选 {len(boxes)} ===")
        print(f"{'idx':<5}{'text':<16}{'wh':>10}{'ar':>6}{'stroke':>8}{'ink':>6}{'bgStd':>7}")
        for i, b in enumerate(boxes):
            s = stroke_ratio(frame, b)
            if s is None:
                continue
            x, y, w, h = b.rect
            print(
                f"#{i:<4d}{b.text[:14]:<16s}{int(w):>4d}x{int(h):<5d}{w / max(h, 1):>6.1f}"
                f"{s['stroke']:>8.3f}{s['ink']:>6.2f}{s['bg_std']:>7.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
