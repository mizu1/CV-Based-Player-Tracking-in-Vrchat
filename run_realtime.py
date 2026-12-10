"""实时定位 VRChat 名字框。

示例：
    python run_realtime.py --window VRChat              # 跟随 VRChat 窗口
    python run_realtime.py --monitor 1 --scale 0.75     # 全屏 + 缩放提速
    python run_realtime.py --region 480,200,960,540     # 只处理屏幕中一块区域
    python run_realtime.py --det-only --json            # 只输出坐标（最快）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import yaml

from src.capture import Region, ScreenCapture, list_windows
from src.nameplate import Nameplate, NameplateLocator
from src.ocr_engine import OCREngine, TextBox, load_engine_from_config
from src.vis import render

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VRChat 名字框实时定位")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--window", default=None, help="窗口标题子串，如 VRChat")
    parser.add_argument("--monitor", type=int, default=None, help="mss 显示器编号")
    parser.add_argument("--region", default=None, help="left,top,width,height")
    parser.add_argument("--roi", default=None, help="只要画面中间这块时给 x0,y0,x1,y1（0~1 归一化）")
    parser.add_argument("--scale", type=float, default=None, help="推理前缩放系数")
    parser.add_argument("--det-max-side", type=int, default=None, help="检测输入最长边（越大越能抓到小字）")
    parser.add_argument("--box-thresh", type=float, default=None, help="检测框置信度阈值（名字印在底板上时用 0.3）")
    parser.add_argument("--stride", type=int, default=None, help="每 N 帧 OCR 一次")
    parser.add_argument("--det-only", action="store_true", help="只检测不识别（返回坐标）")
    parser.add_argument("--no-show", action="store_true", help="不弹出可视化窗口")
    parser.add_argument("--json", action="store_true", help="输出 JSON 行")
    parser.add_argument("--max-frames", type=int, default=0, help="跑多少帧后退出（0=不限）")
    parser.add_argument("--max-crops", type=int, default=24, help="单帧最多识别多少个文本框")
    parser.add_argument("--save-frame", default=None, help="结束时把最后一帧的标注结果保存到该路径")
    parser.add_argument("--warmup", type=int, default=3, help="预热帧数（不计入统计）")
    parser.add_argument("--list-windows", action="store_true", help="列出可见窗口标题后退出")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def make_capture(args: argparse.Namespace, cfg: dict) -> ScreenCapture:
    cap_cfg = dict(cfg.get("capture") or {})
    region = None
    raw_region = args.region or cap_cfg.get("region")
    if raw_region:
        left, top, width, height = (int(v) for v in raw_region)
        region = Region(left, top, width, height)
    monitor = args.monitor if args.monitor is not None else int(cap_cfg.get("monitor", 1))
    window_title = args.window if args.window is not None else cap_cfg.get("window_title")
    return ScreenCapture(
        region=region,
        monitor=monitor,
        window_title=window_title,
        max_fps=float(cap_cfg.get("max_fps", 0)),
    )


def scale_boxes(boxes: list[TextBox], factor: float) -> list[TextBox]:
    if abs(factor - 1.0) < 1e-6:
        return boxes
    inv = 1.0 / factor
    return [TextBox(b.points * inv, b.text, b.score, b.tag) for b in boxes]


def main() -> int:
    args = parse_args()

    if args.list_windows:
        for hwnd, title in list_windows():
            print(f"{hwnd}\t{title}")
        return 0

    cfg = load_config(args.config)
    if args.det_max_side:
        cfg.setdefault("ocr", {})["det_max_side"] = args.det_max_side
    if args.box_thresh is not None:
        cfg.setdefault("ocr", {})["box_thresh"] = args.box_thresh
    if args.roi:
        cfg.setdefault("nameplate", {})["roi"] = [float(v) for v in args.roi.split(",")]
    runtime = dict(cfg.get("runtime") or {})
    scale = float(args.scale if args.scale is not None else cfg["capture"].get("scale", 1.0))
    stride = max(1, int(args.stride if args.stride is not None else runtime.get("stride", 1)))
    det_only = bool(args.det_only or runtime.get("det_only", False))
    log_json = bool(args.json or runtime.get("log_json", True))
    show = not args.no_show and bool(runtime.get("show", True))

    print("[init] 加载 OCR 模型 ...", flush=True)
    t0 = time.perf_counter()
    engine: OCREngine = load_engine_from_config(cfg)
    cap = make_capture(args, cfg)
    locator = NameplateLocator(cfg.get("nameplate"))
    print(
        f"[init] 完成 {time.perf_counter() - t0:.2f}s | 采集区域 {cap.region.as_tuple()} | "
        f"scale={scale} stride={stride} det_only={det_only}",
        flush=True,
    )

    # 预热：让 ONNX Runtime 完成 kernel 选择，避免首帧统计失真
    for _ in range(max(0, args.warmup)):
        frame = cap.grab()
        work = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else frame
        cands = locator.geometry_filter(scale_boxes(engine.detect(work), scale))
        if not det_only and cands:
            engine.recognize(frame, cands, max_crops=args.max_crops)

    frame_idx = 0
    ocr_frames = 0
    last_frame = None
    last_plates: list[Nameplate] = []
    last_boxes: list[TextBox] = []
    ocr_ms_sum = 0.0
    t_start = time.perf_counter()
    show_boxes = False

    try:
        while True:
            loop_start = time.perf_counter()
            frame = cap.grab()
            if frame is None or frame.size == 0:
                break

            if frame_idx % stride == 0:
                work = (
                    cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    if scale != 1.0
                    else frame
                )
                # 两阶段：低分辨率检测定位 → 几何筛选 → 回原分辨率裁剪识别
                locator.set_frame(frame)
                det = scale_boxes(engine.detect(work), scale)
                cands = locator.geometry_filter(det)
                if not det_only and cands:
                    cands = engine.recognize(frame, cands, max_crops=args.max_crops)
                last_boxes = cands
                last_plates = locator.finalize(cands, frame, require_text=not det_only)
                last_frame = frame
                ocr_frames += 1
                ocr_ms_sum += engine.timing.get("det_ms", 0.0) + engine.timing.get("rec_ms", 0.0)

                if log_json:
                    payload = {
                        "ts": round(time.time(), 3),
                        "frame": frame_idx,
                        "count": len(last_plates),
                        "motion": round(locator.gate.motion, 1),
                        "plates": [p.to_dict() for p in last_plates],
                    }
                    print(json.dumps(payload, ensure_ascii=False), flush=True)

            frame_idx += 1
            if show:
                elapsed = time.perf_counter() - t_start
                fps = frame_idx / elapsed if elapsed > 0 else 0.0
                ocr_fps = ocr_frames / elapsed if elapsed > 0 else 0.0
                avg_ms = ocr_ms_sum / max(ocr_frames, 1)
                stats = (
                    f"loop {fps:5.1f} fps | ocr {ocr_fps:5.1f} fps ({avg_ms:6.1f} ms) | "
                    f"plates {len(last_plates)} | frame {frame_idx}"
                )
                canvas = render(frame, last_plates, last_boxes, stats, show_boxes)
                canvas = cv2.resize(canvas, (960, int(960 * canvas.shape[0] / canvas.shape[1])))
                cv2.imshow("VRChat nameplate locator", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("d"):
                    show_boxes = not show_boxes
                if key == ord("s"):
                    out = ROOT / "out" / f"snapshot_{int(time.time())}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out), render(frame, last_plates, last_boxes, "", True))
                    print(f"[snapshot] {out}", flush=True)

            if args.max_frames and frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.close()
        if show:
            cv2.destroyAllWindows()
        if args.save_frame and last_frame is not None:
            out = Path(args.save_frame)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), render(last_frame, last_plates, last_boxes, "", True))
            print(f"[frame] {out.resolve()}", flush=True)

    elapsed = time.perf_counter() - t_start
    print(
        f"[done] {frame_idx} 帧 / {elapsed:.2f}s = {frame_idx / max(elapsed, 1e-6):.1f} fps, "
        f"OCR {ocr_frames} 次, 平均 {ocr_ms_sum / max(ocr_frames, 1):.1f} ms/次",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
