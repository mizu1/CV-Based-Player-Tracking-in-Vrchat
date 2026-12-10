"""侦察：自动走到几个点位、每个点位转一圈，汇总"附近有哪些人可以被跟踪"。

流程：
  1. 站在当前点位，按 `sweep_steps × sweep_degrees` 转满一圈，每个方向先确认名字框；
  2. 按 `route` 走到下一个点位（前进/侧移），再转一圈；
  3. 把多次出现、名字相近的观测合并成同一个人，按"最近的框高"排序输出。

只做观测，不跟随；拿到名单后再用 `run_follow.py --name XXX --osc` 去跟。
"""

from __future__ import annotations

import difflib
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .control import InputController
from .follower import normalize_name
from .nameplate import Nameplate
from .pipeline import LiveLocator

__all__ = ["Candidate", "Scout", "ScoutConfig", "Sighting", "SurveyResult"]

_PRONOUN = r"(?:he|him|his|she|her|hers|they|them|theirs|it|its)"
_PRONOUN_LINE = re.compile(rf"{_PRONOUN}(?:\s*/\s*{_PRONOUN})+", re.IGNORECASE)


@dataclass
class ScoutConfig:
    sweep_steps: int = 8            # 每个点位扫几步
    sweep_degrees: float = 45.0     # 每步转多少度（8×45=360）
    settle_s: float = 0.30          # 转完等画面稳定
    route: list = field(default_factory=lambda: [None, ["W", 0.7], ["D", 0.6], ["W", 0.7]])
    merge_ratio: float = 0.8        # 两个名字多像才算同一个人
    min_height: float = 12.0        # 太小的框（远处糊字）不计入候选
    repeats_required: int = 2       # 至少被看到几次才算"可跟踪"
    max_seconds: float = 180.0      # 总时长上限

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "ScoutConfig":
        cfg = dict(cfg or {})
        inst = cls()
        for key, value in cfg.items():
            if hasattr(inst, key):
                setattr(inst, key, value)
        return inst


@dataclass
class Sighting:
    text: str
    key: str
    height: float
    point: int
    heading: float
    track_id: int
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0

    def __post_init__(self) -> None:
        if not self.key:  # 允许只传 text，key 自动归一化，避免空 key 互相匹配
            self.key = normalize_name(self.text)

    def same_line(self, other: "Sighting", ratio: float = 0.5, gap_ratio: float = 2.0) -> bool:
        """同一次扫描、同一行且横向相邻 —— 同一个名字板被切开的两段。"""
        if self.point != other.point or abs(self.heading - other.heading) > 1e-3:
            return False
        if min(self.height, other.height) / max(self.height, other.height) < ratio:
            return False
        dy = abs((self.y + self.height / 2) - (other.y + other.height / 2))
        if dy > 0.6 * max(self.height, other.height):
            return False
        gap = max(self.x, other.x) - min(self.x + self.width, other.x + other.width)
        return gap <= gap_ratio * max(self.height, other.height)


@dataclass
class Candidate:
    key: str
    title: str = ""
    sightings: int = 0
    points: set[int] = field(default_factory=set)
    best_height: float = 0.0
    last_track_id: int = -1
    last_point: int = -1
    last_heading: float = 0.0
    variants: set[str] = field(default_factory=set)
    samples: list[Sighting] = field(default_factory=list)

    @property
    def flag(self) -> str:
        """粗筛提示：大字号多半是墙上海报/招牌，不是玩家。"""
        if len(self.points) > 1:
            return ""  # 在多个点位都出现过，基本可以确认是真人
        if self.best_height > 60:
            return "大字号(疑似场景文字)"
        if self.sightings <= 2:
            return "单点少量(可能路过)"
        return ""

    def to_dict(self) -> dict:
        return {
            "name": self.title,
            "variants": sorted(self.variants),
            "sightings": self.sightings,
            "points": sorted(self.points),
            "best_height": round(self.best_height, 1),
            "track_id": self.last_track_id,
            "last_point": self.last_point,
            "last_heading": round(self.last_heading, 0),
            "flag": self.flag,
        }


@dataclass
class SurveyResult:
    candidates: list[Candidate]
    points: int
    scans: int
    elapsed: float
    sightings: list[Sighting] = field(default_factory=list)

    repeats_required: int = 2
    ocr_candidates: int = 0
    recognized_texts: int = 0

    @property
    def trackable(self) -> list[Candidate]:
        return [c for c in self.candidates if c.sightings >= self.repeats_required]

    def to_dict(self) -> dict:
        return {
            "points": self.points,
            "scans": self.scans,
            "elapsed": round(self.elapsed, 1),
            "ocr_candidates": self.ocr_candidates,
            "recognized_texts": self.recognized_texts,
            "count": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates],
        }


class Scout:
    def __init__(
        self,
        live: LiveLocator,
        controls: InputController,
        cfg: ScoutConfig | None = None,
        log=print,
    ) -> None:
        self.live = live
        self.controls = controls
        self.cfg = cfg or ScoutConfig()
        self.log = log
        self.heading = 0.0
        self.scans = 0
        self.ocr_candidates = 0
        self.recognized_texts = 0
        self.sightings: list[Sighting] = []
        self.check_control = None
        self.on_scan = None

    # ---------- 基础动作 ----------
    def _scan(self) -> list[Nameplate]:
        if self.check_control is not None:
            self.check_control()
        frame, plates, candidates = self.live.scan()
        if self.on_scan is not None:
            self.on_scan(frame, plates)
        self.scans += 1
        self.ocr_candidates += len(candidates)
        self.recognized_texts += sum(bool(box.text.strip()) for box in candidates)
        return plates

    def _rotate(self, degrees: float) -> None:
        if self.check_control is not None:
            self.check_control()
        self.controls.rotate(degrees)
        self.heading = (self.heading + degrees) % 360.0
        time.sleep(self.cfg.settle_s)

    def _move(self, key: str, duration: float) -> None:
        if self.check_control is not None:
            self.check_control()
        self.controls.tap(str(key), float(duration))
        time.sleep(max(0.2, float(duration)))

    # ---------- 单点扫视 ----------
    def sweep(self, point: int, deadline: float) -> int:
        found = 0
        for _ in range(self.cfg.sweep_steps):
            if time.time() > deadline:
                break
            confirmed: dict[int, Nameplate] = {}
            for _ in range(max(1, self.live.locator.min_hits)):
                if time.time() > deadline:
                    break
                for plate in self._scan():
                    confirmed[plate.track_id] = plate
            plates = list(confirmed.values())
            for plate in plates:
                name = plate.text.strip()
                if plate.rect[3] < self.cfg.min_height or not name or _PRONOUN_LINE.fullmatch(name):
                    continue
                self.sightings.append(
                    Sighting(
                        text=name,
                        key=normalize_name(name),
                        height=float(plate.rect[3]),
                        point=point,
                        heading=self.heading,
                        track_id=plate.track_id,
                        x=float(plate.rect[0]),
                        y=float(plate.rect[1]),
                        width=float(plate.rect[2]),
                    )
                )
                found += 1
            if self.log and plates:
                self.log(
                    f"    点位{point + 1} 朝向{self.heading:3.0f}°: "
                    + ", ".join(f"{p.text}({p.rect[3]:.0f}px)" for p in plates[:5])
                )
            if time.time() <= deadline:
                self._rotate(self.cfg.sweep_degrees)
        return found

    # ---------- 汇总 ----------
    def aggregate(self) -> list[Candidate]:
        candidates: list[Candidate] = []
        for sight in self.sightings:
            target = None
            for cand in candidates:
                if (
                    cand.key == sight.key
                    or sight.key in cand.key
                    or cand.key in sight.key
                    or difflib.SequenceMatcher(None, cand.key, sight.key).ratio() >= self.cfg.merge_ratio
                    or any(s.same_line(sight) for s in cand.samples[-12:])
                ):
                    target = cand
                    break
            if target is None:
                target = Candidate(key=sight.key)
                candidates.append(target)
            target.sightings += 1
            target.samples.append(sight)
            target.points.add(sight.point)
            target.variants.add(sight.text)
            if len(sight.text) > len(target.title):
                target.title = sight.text
            if sight.height >= target.best_height:
                target.best_height = sight.height
                target.last_track_id = sight.track_id
                target.last_point = sight.point
                target.last_heading = sight.heading
        # 排序：跨点位出现过 > 出现次数 > 框高（越近越靠前）
        # 只按框高排会把墙上海报顶到第一（海报字大但不会在多个点位出现）
        candidates.sort(key=lambda c: (-len(c.points), -c.sightings, -c.best_height))
        return candidates

    # ---------- 对外入口 ----------
    def run(self) -> SurveyResult:
        start = time.time()
        deadline = start + self.cfg.max_seconds
        self.sightings.clear()
        self.scans = 0
        self.ocr_candidates = 0
        self.recognized_texts = 0
        self.heading = 0.0

        if self.controls.enabled and not self.controls.focus():
            raise RuntimeError("目标窗口未在前台")

        points = 0
        for index, action in enumerate(self.cfg.route):
            if time.time() > deadline:
                break
            if action:
                self.log(f"[scout] 移动点位: {action[0]} {float(action[1]):.1f}s")
                self._move(str(action[0]), float(action[1]))
            self.log(f"[scout] 点位 {index + 1}/{len(self.cfg.route)}：原地转一圈")
            self.sweep(index, deadline)
            points += 1

        candidates = self.aggregate()
        return SurveyResult(
            candidates=candidates,
            points=points,
            scans=self.scans,
            elapsed=time.time() - start,
            sightings=list(self.sightings),
            repeats_required=self.cfg.repeats_required,
            ocr_candidates=self.ocr_candidates,
            recognized_texts=self.recognized_texts,
        )


def summarize(result: SurveyResult) -> str:
    lines = [
        f"扫描 {result.scans} 次 / {result.points} 个点位 / 用时 {result.elapsed:.1f}s",
        f"共 {len(result.candidates)} 个候选，其中 {len(result.trackable)} 个可跟踪（出现≥2次）",
    ]
    if not result.candidates:
        lines.append(f"（{result.ocr_candidates} 个 OCR 候选框，{result.recognized_texts} 个读出文字，未确认名字框）")
        return "\n".join(lines)
    for i, cand in enumerate(result.candidates, 1):
        tag = "可跟踪" if cand.sightings >= result.repeats_required else "仅一次"
        extra = f" {cand.flag}" if cand.flag else ""
        lines.append(
            f"  {i:2d}. {cand.title:<18s} 框高 {cand.best_height:4.0f}px  "
            f"出现 {cand.sightings:2d} 次 / {len(cand.points)} 个点位  "
            f"id=#{cand.last_track_id}  朝向{cand.last_heading:3.0f}°  [{tag}]{extra}"
        )
    return "\n".join(lines)
