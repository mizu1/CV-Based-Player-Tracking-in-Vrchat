"""侦察：自动走几个点位、各转一圈，列出附近有哪些人可以被跟踪。

    python run_scout.py                    # 演练（不动角色，只扫当前视野）
    python run_scout.py --osc              # 真跑：会转视角 + 走点位
    python run_scout.py --osc --points 2    # 只查两个点位

退出码：0 = 至少找到一个可跟踪的人，2 = 没找到。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from src.capture import Region, ScreenCapture, bring_to_front
from src.control import InputController
from src.nameplate import NameplateLocator
from src.ocr_engine import load_engine_from_config
from src.osc_control import OscInputController
from src.pipeline import LiveLocator
from src.scout import Scout, ScoutConfig, summarize

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="侦察附近可跟踪的玩家")
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--window", default=None)
    p.add_argument("--monitor", type=int, default=None)
    p.add_argument("--region", default=None, help="left,top,width,height")
    p.add_argument("--osc", type=int, nargs="?", const=9000, default=None, help="用 OSC 控制（默认端口 9000）")
    p.add_argument("--points", type=int, default=None, help="只查前 N 个点位")
    p.add_argument("--sweep-steps", type=int, default=None, help="每个点位扫几步（每步 45°）")
    p.add_argument("--dry-run", action="store_true", help="不转动也不移动，只扫当前视野")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    cap_cfg = dict(cfg.get("capture") or {})

    scout_cfg = ScoutConfig.from_dict(cfg.get("scout"))
    if args.points is not None:
        scout_cfg.route = scout_cfg.route[: max(1, args.points)]
    if args.sweep_steps is not None:
        scout_cfg.sweep_steps = max(1, args.sweep_steps)

    region = None
    raw = args.region or cap_cfg.get("region")
    if raw:
        left, top, width, height = (int(v) for v in raw)
        region = Region(left, top, width, height)
    capture = ScreenCapture(
        region=region,
        monitor=args.monitor if args.monitor is not None else int(cap_cfg.get("monitor", 1)),
        window_title=args.window if args.window is not None else cap_cfg.get("window_title"),
    )

    engine = load_engine_from_config(cfg)
    locator = NameplateLocator(cfg.get("nameplate"))
    live = LiveLocator(
        engine, locator, capture,
        scale=float(cap_cfg.get("scale", 1.0)),
        max_crops=int((cfg.get("runtime") or {}).get("max_crops", 24)),
    )

    if args.osc is not None and not args.dry_run:
        controls = OscInputController(port=args.osc, enabled=True,
                                      turn_deg_per_sec=float((cfg.get("follow") or {}).get("turn_deg_per_sec", 190.0)),
                                      look_sign=float((cfg.get("follow") or {}).get("look_sign", 1)))
    else:
        controls = InputController(window_title=capture.window_title or "", enabled=False)

    if capture.window_title:
        bring_to_front(capture.window_title)

    mode = "DRY-RUN（只扫当前视野）" if not controls.enabled else f"OSC LIVE（:{args.osc}，会转视角/走点位）"
    print(f"[init] {mode} | 区域 {capture.region.as_tuple()} | 点位 {len(scout_cfg.route)} × {scout_cfg.sweep_steps} 步")

    scout = Scout(live, controls, scout_cfg, log=lambda m: print(m, flush=True))
    try:
        result = scout.run()
    except KeyboardInterrupt:
        controls.release_all()
        capture.close()
        print("\n[abort] 用户中断")
        return 130
    except RuntimeError as exc:
        controls.release_all()
        capture.close()
        print(f"[error] {exc}")
        return 3
    finally:
        controls.release_all()

    capture.close()
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print("\n==== 调查结果 ====")
        print(summarize(result))
        if result.trackable:
            best = next((c for c in result.trackable if not c.flag), result.trackable[0])
            names = "、".join(c.title for c in result.trackable[:4])
            print(f"\n建议跟这位（多点确认最稳）：python run_follow.py --name {best.title} --osc")
            print(f"（其他可跟踪目标：{names}）")
    return 0 if result.trackable else 2


if __name__ == "__main__":
    sys.exit(main())
