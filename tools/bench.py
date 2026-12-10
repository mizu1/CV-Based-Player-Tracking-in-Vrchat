"""在本机测速：检测 / 识别 / 端到端耗时，用于挑选 det_max_side 与模型档位。

用法：
    python tools/bench.py assets/test_scene.png
    python tools/bench.py --cuda false            # 测 CPU 表现
    python tools/bench.py --det-max-side 736      # 换检测分辨率
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nameplate import NameplateLocator  # noqa: E402
from src.ocr_engine import OCREngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR 性能测试")
    parser.add_argument("image", nargs="?", default=str(ROOT / "assets/test_scene.png"))
    parser.add_argument("--cuda", default="true", help="true/false")
    parser.add_argument("--det-max-side", type=int, default=960)
    parser.add_argument("--det-model", default="small", choices=["tiny", "small", "medium"])
    parser.add_argument("--rec-model", default="small", choices=["tiny", "small", "medium"])
    parser.add_argument("--repeat", type=int, default=8)
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"无法读取: {args.image}")
        return 1

    engine = OCREngine(
        det_model_type=args.det_model,
        rec_model_type=args.rec_model,
        det_max_side=args.det_max_side,
        use_cuda=args.cuda.lower() in ("1", "true", "yes"),
    )
    locator = NameplateLocator({})
    print(f"图像 {image.shape[1]}x{image.shape[0]} | 设备 {engine.device_note} | det={args.det_model} rec={args.rec_model}")

    # 预热
    locator.set_frame(image)
    det = engine.detect(image)
    cands = locator.geometry_filter(det)
    engine.recognize(image, cands)

    det_t, rec_t, all_t = [], [], []
    boxes = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        det = engine.detect(image)
        det_t.append(engine.timing.get("det_ms", 0.0))
        cands = locator.geometry_filter(det)
        boxes = engine.recognize(image, cands)
        rec_t.append(engine.timing.get("rec_ms", 0.0))
        all_t.append((time.perf_counter() - start) * 1000)

    plates = locator.finalize(boxes, image)
    print(f"检测框 {len(det)} | 候选 {len(cands)} | 名字框 {len(plates)}")
    print(
        f"det 中位 {statistics.median(det_t):6.0f}ms | "
        f"rec 中位 {statistics.median(rec_t):6.0f}ms | "
        f"端到端 中位 {statistics.median(all_t):6.0f}ms "
        f"(最小 {min(all_t):.0f} / 最大 {max(all_t):.0f})"
    )
    print(f"≈ {1000 / max(statistics.median(all_t), 1e-6):.1f} fps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
