"""对单张图片做 OCR 名字框定位，用于验证部署与调参。

用法：
    python tools/ocr_image.py assets/test_scene.png --save out/annotated.png
    python tools/ocr_image.py assets/test_scene.png --scale 0.6 --det-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nameplate import NameplateLocator  # noqa: E402
from src.ocr_engine import OCREngine, TextBox, load_engine_from_config  # noqa: E402
from src.vis import render  # noqa: E402


def scale_boxes(boxes: list[TextBox], factor: float) -> list[TextBox]:
    if abs(factor - 1.0) < 1e-6:
        return boxes
    inv = 1.0 / factor
    return [TextBox(b.points * inv, b.text, b.score, b.tag) for b in boxes]


def main() -> int:
    parser = argparse.ArgumentParser(description="图片 OCR 名字框定位")
    parser.add_argument("image")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--scale", type=float, default=1.0, help="检测前缩放（模拟实时管线）")
    parser.add_argument("--det-max-side", type=int, default=None, help="覆盖配置里的检测最长边")
    parser.add_argument("--box-thresh", type=float, default=None, help="覆盖配置里的检测框阈值")
    parser.add_argument("--det-only", action="store_true")
    parser.add_argument("--save", default=None, help="保存标注图路径")
    parser.add_argument("--json", default=None, help="保存 JSON 结果路径")
    parser.add_argument("--repeat", type=int, default=3, help="耗时统计的重复次数")
    args = parser.parse_args()

    img_path = Path(args.image)
    image = cv2.imread(str(img_path))
    if image is None:
        print(f"无法读取图片: {img_path}")
        return 1

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if args.det_max_side:
        cfg.setdefault("ocr", {})["det_max_side"] = args.det_max_side
    if args.box_thresh is not None:
        cfg.setdefault("ocr", {})["box_thresh"] = args.box_thresh

    engine: OCREngine = load_engine_from_config(cfg)
    locator = NameplateLocator(cfg.get("nameplate"))

    work = image
    if args.scale != 1.0:
        work = cv2.resize(image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)

    timings: list[float] = []
    boxes = []
    plates = []
    locator.set_frame(image)
    for _ in range(max(1, args.repeat)):
        start = time.perf_counter()
        det = scale_boxes(engine.detect(work), args.scale)
        boxes = locator.geometry_filter(det)
        if not args.det_only and boxes:
            boxes = engine.recognize(image, boxes)
        timings.append((time.perf_counter() - start) * 1000.0)
        plates = locator.finalize(boxes, image, require_text=not args.det_only)

    print(f"图片: {img_path}  尺寸: {image.shape[1]}x{image.shape[0]}  scale={args.scale}")
    print(f"文本框: {len(boxes)}  名字框: {len(plates)}")
    print(f"耗时: 首次 {timings[0]:.0f} ms  稳态 {min(timings):.0f} ms（{args.repeat} 次取最小）")
    print("-" * 78)
    for plate in plates:
        x, y, w, h = plate.rect
        print(
            f"#{plate.track_id:<3d} {plate.text:<22s} score={plate.score:.3f} "
            f"box=({x:6.0f},{y:6.0f},{w:5.0f},{h:5.0f}) center=({x + w / 2:6.0f},{y + h / 2:6.0f})"
        )

    result = {
        "image": img_path.name,
        "size": {"width": image.shape[1], "height": image.shape[0]},
        "latency_ms": round(min(timings), 1),
        "text_boxes": len(boxes),
        "nameplates": [p.to_dict() for p in plates],
    }

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[json] {out.resolve()}")

    annotated = render(image, plates, boxes, f"{min(timings):.0f} ms | plates {len(plates)}", True)
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), annotated)
        print(f"[image] {out.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
