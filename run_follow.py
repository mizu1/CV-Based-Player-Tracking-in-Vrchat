"""按昵称锁定并跟随某个玩家。

    python run_follow.py --name Kamu                 # 演练：只识别和规划，不动角色
    python run_follow.py --name Kamu --live          # 真的转视角/移动（会操作你的角色）

退出码：0 = 找到并跟随成功，2 = 找不到目标，3 = 运行错误。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import yaml

from src.capture import Region, ScreenCapture, bring_to_front, is_foreground
from src.control import InputController, emergency_stop_pressed
from src.follower import FollowConfig, FollowResult, TargetFollower, TargetMatcher
from src.mapping import SceneMapper
from src.nameplate import NameplateLocator
from src.ocr_engine import load_engine_from_config
from src.navigation import SemanticNavigator
from src.osc_control import OscInputController
from src.pipeline import LiveLocator
from src.vis import render

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="按昵称跟随 VRChat 玩家")
    p.add_argument("--name", required=True, help="要跟随的昵称（支持模糊匹配）")
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--window", default=None, help="窗口标题，默认取 config 的 capture.window_title")
    p.add_argument("--monitor", type=int, default=None)
    p.add_argument("--region", default=None, help="left,top,width,height")
    p.add_argument("--det-max-side", type=int, default=None)
    p.add_argument("--box-thresh", type=float, default=None)
    p.add_argument("--live", action="store_true", help="用鼠标/键盘真的操作角色（默认只演练）")
    p.add_argument("--osc", type=int, nargs="?", const=9000, default=None,
                   help="改用 VRChat OSC 控制，默认端口 9000（相当于 --live，且不需要窗口焦点）")
    p.add_argument("--no-follow", action="store_true", help="只搜索定位，找到就退出")
    p.add_argument("--max-seconds", type=float, default=None, help="总时长上限")
    p.add_argument("--forever", action="store_true", help="一直跟下去，直到按 F10 或 Ctrl+C")
    p.add_argument("--search-seconds", type=float, default=None, help="搜索阶段上限")
    p.add_argument("--follow-seconds", type=float, default=None, help="锁定后跟随时长")
    p.add_argument("--match-ratio", type=float, default=None, help="昵称相似度阈值 0~1")
    p.add_argument("--verbose", action="store_true", help="逐帧打印目标位置与转角")
    p.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    p.add_argument("--save-frame", default=None, help="保存最后一帧的标注图")
    return p.parse_args()


def build_capture(args, cfg) -> ScreenCapture:
    cap_cfg = dict(cfg.get("capture") or {})
    region = None
    raw = args.region or cap_cfg.get("region")
    if raw:
        left, top, width, height = (int(v) for v in raw)
        region = Region(left, top, width, height)
    monitor = args.monitor if args.monitor is not None else int(cap_cfg.get("monitor", 1))
    window_title = args.window if args.window is not None else cap_cfg.get("window_title")
    return ScreenCapture(
        region=region, monitor=monitor, window_title=window_title, max_fps=float(cap_cfg.get("max_fps", 0))
    )


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if args.det_max_side:
        cfg.setdefault("ocr", {})["det_max_side"] = args.det_max_side
    if args.box_thresh is not None:
        cfg.setdefault("ocr", {})["box_thresh"] = args.box_thresh
    # 单帧结果要立即可用：跟随时靠"连续丢失计数"判跟丢，不靠 min_hits 预热
    cfg.setdefault("nameplate", {})["min_hits"] = 1

    follow_cfg = FollowConfig.from_dict(cfg.get("follow"))
    if args.match_ratio is not None:
        follow_cfg.match_ratio = args.match_ratio
    if args.search_seconds is not None:
        follow_cfg.search_seconds = args.search_seconds
    if args.follow_seconds is not None:
        follow_cfg.follow_seconds = args.follow_seconds

    engine = load_engine_from_config(cfg)
    capture = build_capture(args, cfg)
    navigator = SemanticNavigator(cfg.get("navigation"), prefer_cuda=engine.use_cuda)
    mapper = SceneMapper(cfg.get("mapping"), navigator.segmenter, prefer_cuda=engine.use_cuda)
    locator = NameplateLocator(cfg.get("nameplate"))
    live = LiveLocator(
        engine, locator, capture,
        scale=float(cfg["capture"].get("scale", 1.0)),
        max_crops=int((cfg.get("runtime") or {}).get("max_crops", 24)),
        mapper=mapper,
        map_fov=follow_cfg.fov_deg,
    )
    follow_raw = dict(cfg.get("follow") or {})
    if args.osc is not None:
        controls = OscInputController(
            port=args.osc,
            enabled=True,
            turn_deg_per_sec=float(follow_raw.get("turn_deg_per_sec", 150.0)),
        )
    else:
        controls = InputController(
            window_title=capture.window_title or "",
            enabled=bool(args.live),
            deg_per_px=float(follow_raw.get("mouse_deg_per_px", 0.5)),
        )
    follower = TargetFollower(live, controls, follow_cfg, log=lambda m: print(m, flush=True),
                              navigator=navigator, mapper=mapper)
    follower.matcher = TargetMatcher(args.name, follow_cfg.match_ratio)
    follower.verbose = bool(args.verbose)
    follower.stop_check = emergency_stop_pressed
    if args.forever:
        follow_cfg.follow_seconds = 0  # 0 = 不限时长
        print("[init] 永久跟随模式：按 F10 或 Ctrl+C 停止", flush=True)

    window = capture.window_title
    if window:
        if not bring_to_front(window):
            print(f"[warn] 无法把 {window!r} 切到前台：截图会抓到别的窗口，请手动切过去")
        follower.guard = lambda: is_foreground(window)

    if args.osc is not None:
        mode = f"OSC LIVE（127.0.0.1:{args.osc}，会操作角色）"
    else:
        mode = "LIVE 鼠标/键盘（会操作角色）" if args.live else "DRY-RUN（只识别与规划）"
    print(
        f"[init] {mode} | 目标 {args.name!r} | 区域 {capture.region.as_tuple()} | "
        f"det_max_side={cfg['ocr'].get('det_max_side')} box_thresh={cfg['ocr'].get('box_thresh')}",
        flush=True,
    )

    try:
        if args.no_follow:
            plates = follower._scan()
            target = follower.matcher.match(plates)
            if target is not None:
                result = follower._result(True, "found", target, 1, "当前画面已找到目标")
            else:
                visible = ", ".join(p.text for p in plates[:6]) or "无"
                result = FollowResult(
                    False, "not_found", args.name, 0.0, live.frames, 1,
                    message=f"当前画面没有匹配 {args.name!r} 的名字框；画面里的名字框: {visible}",
                )
        else:
            result = follower.run(args.name, args.max_seconds)
    except KeyboardInterrupt:
        controls.release_all()
        capture.close()
        print("\n[abort] 用户中断")
        return 130
    finally:
        controls.release_all()

    if args.save_frame and live.last_frame is not None:
        plates = live.last_plates
        canvas = render(live.last_frame, plates, None, "", False)
        if result.box:
            x, y, w, h = (int(round(v)) for v in result.box)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 255), 3)
        out = Path(args.save_frame)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)
        print(f"[frame] {out.resolve()}")

    capture.close()

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False))
    else:
        tag = "跟随成功" if result.ok else ("已停止" if result.status == "aborted" else "找不到目标")
        detected = f"(识别: {result.text})" if result.text and result.text != result.name else ""
        print(f"\n[{tag}] status={result.status} 目标={result.name}{detected} "
              f"id={result.track_id} box={result.box} 耗时={result.elapsed:.1f}s 扫描={result.scans} 次")
        if result.message:
            print(f"         {result.message}")
        if result.moves:
            print(f"         动作序列（{len(result.moves)} 条）: {', '.join(result.moves[:8])}"
                  f"{' ...' if len(result.moves) > 8 else ''}")
    if result.status == "aborted":
        return 130
    return 0 if result.ok else 2


if __name__ == "__main__":
    sys.exit(main())
