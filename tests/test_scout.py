"""侦察汇总自测：同名合并、碎片合并、排序与标记。不依赖 OCR / 输入。

运行：python tests/test_scout.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scout import Scout, ScoutConfig, Sighting  # noqa: E402
from src.nameplate import NameplateLocator  # noqa: E402
from src.ocr_engine import TextBox  # noqa: E402
from src.pipeline import LiveLocator  # noqa: E402

RESULTS: list[bool] = []


def check(name: str, ok: bool) -> None:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def sight(text: str, point: int, heading: float, h: float, x: float = 800.0, w: float = 120.0, y: float = 400.0):
    return Sighting(text=text, key="", height=h, point=point, heading=heading, track_id=0, x=x, y=y, width=w)


def check_sweep_confirms_each_heading() -> None:
    gray = np.random.default_rng(17).integers(0, 255, (180, 320, 1), dtype=np.uint8)
    frame = np.repeat(gray, 3, axis=2)
    turns = []

    def detect(_frame):
        x = 45 if not turns else 210
        name = TextBox(np.float32([[x, 48], [x + 60, 48], [x + 60, 66], [x, 66]]), "Alice", 0.98)
        pronouns = TextBox(name.points + np.float32([0, 30]), "he/him", 0.98)
        return [name, pronouns]

    engine = SimpleNamespace(detect=detect, recognize=lambda _frame, boxes, **_kwargs: boxes)
    locator = NameplateLocator({"min_hits": 2})
    live = LiveLocator(engine, locator, SimpleNamespace(grab=lambda: frame))
    controls = SimpleNamespace(enabled=False, rotate=turns.append)
    cfg = ScoutConfig(sweep_steps=2, settle_s=0, route=[None])
    survey = Scout(live, controls, cfg, log=lambda *_: None).run()
    check("每个朝向读两帧确认名字框，统计时每个朝向只算一次",
          survey.scans == 4 and turns == [45, 45] and survey.ocr_candidates == 8 and survey.recognized_texts == 8
          and len(survey.trackable) == 1 and survey.trackable[0].sightings == 2)
    check("代词副标题不出现在侦察的玩家列表", [candidate.title for candidate in survey.candidates] == ["Alice"])


def main() -> int:
    cfg = ScoutConfig()
    scout = Scout(None, None, cfg, log=lambda *_: None)

    # 1) 同一个名字在不同点位出现 → 合并成一个候选
    scout.sightings = [
        sight("Kamu", 0, 0, 30),
        sight("Kamu", 1, 90, 42),
        sight("kamu", 2, 180, 36),
    ]
    cands = scout.aggregate()
    check("同名跨点位合并", len(cands) == 1 and len(cands[0].points) == 3 and cands[0].sightings == 3)
    check("取最高框高作为最近距离", abs(cands[0].best_height - 42) < 0.1)

    # 2) 同一块名字板被切成两段（同一次扫描、同行、相邻）→ 合并
    scout.sightings = [
        sight("poipoisiophir", 0, 45, 36, x=700, w=150),
        sight("ina", 0, 45, 18, x=865, w=50, y=408),
    ]
    cands = scout.aggregate()
    check("同行碎片按位置合并", len(cands) == 1 and cands[0].sightings == 2)

    # 3) 不同朝向的碎片不合并（避免把两条无关文字并起来）
    scout.sightings = [
        sight("Alpha", 0, 0, 30, x=700),
        sight("Alpha", 0, 90, 30, x=700),
        sight("Beta", 0, 0, 30, x=1500),  # 同朝向但隔得远，不该被当成碎片
    ]
    cands = scout.aggregate()
    check("远距离不同文字不误并", len(cands) == 2)

    # 4) 排序：跨点位多的优先，而不是单纯框高
    scout.sightings = [
        sight("Poster", 0, 0, 80, x=200, w=400),   # 大字号但只在一个点位
        sight("Player", 0, 90, 30, x=900, w=120),
        sight("Player", 1, 90, 32, x=900, w=120),
    ]
    cands = scout.aggregate()
    check("跨点位优先于框高", cands[0].title == "Player")

    # 5) 大字号单点候选被标记为疑似场景文字
    poster = next(c for c in cands if c.title == "Poster")
    check("海报被标记", "场景文字" in poster.flag)

    check_sweep_confirms_each_heading()

    ok = all(RESULTS)
    print(f"\n{'全部通过' if ok else '存在失败项'} ({sum(RESULTS)}/{len(RESULTS)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
