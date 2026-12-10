"""按昵称锁定某个玩家并跟随。

流程：
  1. 当前画面里找名字匹配的目标；
  2. 找不到 → 原地扫视一圈；
  3. 还找不到 → 沿固定路线（前进/侧移/后退）走一段，每到一个点再扫视一圈；
  4. 找到后持续跟随：水平居中（转视角）+ 按名字框高度维持距离（前进/后退）；
  5. 跟丢超过 N 帧 → 回到搜索流程。

目标身份用两重线索保持：**昵称**（模糊匹配，容忍 OCR 错字）和**名字框尺寸**（同一玩家在
同一距离下框高稳定，用来在昵称识别失败时重新接上）。
"""

from __future__ import annotations

import difflib
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .control import InputController
from .filters import estimate_camera_yaw
from .mapping import SceneMapper, TrackedTarget
from .nameplate import Nameplate, rect_iou
from .navigation import SemanticNavigator
from .ocr_engine import TextBox
from .osc_control import OscInputController
from .pipeline import LiveLocator
from .road import estimate_road, ground_view_changed

__all__ = ["FollowResult", "TargetMatcher", "TargetFollower", "WindowLostError", "normalize_name"]


class WindowLostError(RuntimeError):
    """目标窗口不在前台 —— 此时截到的是别的窗口，必须停下而不是乱操作。"""


class StopRequested(RuntimeError):
    """用户按了急停键。"""

_EDGE = " \t_-—–|/\\~`'\".,:;·•*#!?()[]{}<>"


def normalize_name(text: str) -> str:
    """归一化昵称：去首尾装饰符、去空格、转小写。"""
    core = text.strip(_EDGE)
    return "".join(core.split()).lower()


class TargetMatcher:
    def __init__(self, name: str, min_ratio: float = 0.7, aliases: list[str] | None = None) -> None:
        self.name = name
        self.key = normalize_name(name)
        self.min_ratio = float(min_ratio)
        self.aliases = {normalize_name(alias) for alias in aliases or []}
        self.aliases.discard("")
        suffix = re.search(r"[_-](\d{2,})$", self.key)
        self.numeric_suffix = suffix[1] if suffix else None

    def is_exact(self, text: str) -> bool:
        return bool(self.key) and normalize_name(text) == self.key

    def is_verified(self, text: str) -> bool:
        return self.is_exact(text) or normalize_name(text) in self.aliases

    def score(self, text: str) -> float:
        cand = normalize_name(text)
        if not cand or not self.key:
            return 0.0
        if cand == self.key:
            return 1.0
        if cand in self.aliases:
            return 0.99
        if cand.isdecimal() and self.numeric_suffix == cand:
            return 0.0
        if self.key in cand or cand in self.key:
            shorter, longer = sorted((len(cand), len(self.key)))
            return 0.8 + 0.2 * (shorter / max(longer, 1))
        return difflib.SequenceMatcher(None, cand, self.key).ratio()

    def match(self, plates: list[Nameplate]) -> Nameplate | None:
        ranked = sorted(((self.score(p.text), p) for p in plates), key=lambda pair: pair[0], reverse=True)
        if not ranked or ranked[0][0] < self.min_ratio:
            return None
        score, best = ranked[0]
        if len(ranked) > 1:
            next_score = ranked[1][0]
            if next_score == score or (score < 1.0 and next_score >= self.min_ratio and score - next_score < 0.05):
                return None
        return best


@dataclass
class FollowConfig:
    match_ratio: float = 0.7       # 首次锁定用的相似度阈值
    relock_ratio: float = 0.85     # 锁定后再认人用的阈值（更严，防跳到同名的人）
    relock_px_ratio: float = 0.12  # 锁定后允许的位置跳变（相对画面宽度）
    fov_deg: float = 90.0          # 游戏水平 FOV（OSC 实测这台机器 90° 换算吻合）
    fov_v_deg: float = 55.0        # 垂直 FOV，仅 vertical_aim 用
    aim_gain: float = 0.45         # 居中增益（<1 防过冲；反馈慢时降低更稳）
    aim_dead_px: int = 480         # 1920px 基准的横向对准上限，也用作可选纵向瞄准阈值
    max_turn_deg: float = 30.0     # 单次最大转角，防止甩飞
    walk_center_px: float = 300.0  # 1920px 基准的横向前进范围
    det_only_when_locked: bool = True  # 锁定后只检测不识别（快 3 倍），靠轨迹 ID 跟人
    verify_every: int = 4          # 每隔多少次扫描做一次完整识别，核对昵称
    vertical_aim: bool = False     # 是否用 LookVertical 修正俯仰（需先校准正负号）
    near_height: float = 82.0      # 缺少深度时，用名字框高度估算后退时机
    far_height: float = 54.0       # 缺少深度时，用名字框高度估算前进时机
    height_hysteresis: float = 8.0
    advance_distance_m: float = 2.8
    stop_distance_m: float = 2.1
    retreat_distance_m: float = 1.05
    ocr_name_aliases: dict[str, list[str]] = field(default_factory=dict)
    track_people: bool = True
    identity_check_s: float = 1.1
    move_tap: float = 0.22         # 每次前进/后退的按键时长
    settle_s: float = 0.25         # 转视角后等画面稳定
    follow_settle_s: float = 0.08  # 已锁定玩家时更快重扫
    lost_limit: int = 5            # 连续多少次没找到算跟丢
    lost_grace_s: float = 0.55     # 短遮挡至少等待这段时间，再主动转头重找
    road_search_steps: int = 4     # 每个方向沿确认的通道最多走几步，0 仅原地搜寻
    track_grace: int = 2           # 轨迹缓存允许的漏检帧数（扛 OCR 抖动）
    adopt_frames: int = 3          # 靠框尺寸重接时，连续多少帧才认这个新轨迹
    sweep_steps: int = 12          # 全圈扫视的期望采样数
    sweep_degrees: float = 30.0    # 全圈扫视时的期望最大间隔
    route: list = field(default_factory=lambda: [["W", 0.6], ["W", 0.6], ["D", 0.5], ["S", 0.7], ["S", 0.7], ["A", 0.5]])
    route_cycles: int = 2          # 固定路线走几轮
    search_seconds: float = 45.0   # 搜索阶段的时间上限
    follow_seconds: float = 600.0   # 锁定后持续跟随多久
    relock_retries: int = 2        # 跟丢后重新搜索的次数

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "FollowConfig":
        cfg = dict(cfg or {})
        inst = cls()
        for key, value in cfg.items():
            if hasattr(inst, key):
                setattr(inst, key, value)
        return inst


@dataclass
class FollowResult:
    ok: bool
    status: str            # found / not_found / lost / timeout
    name: str
    elapsed: float
    frames: int
    scans: int
    track_id: int | None = None
    box: tuple[float, float, float, float] | None = None
    text: str = ""
    message: str = ""
    moves: list[str] = field(default_factory=list)
    full_sweeps: int = 0
    exact_name_reads: int = 0
    exact_nameplates: int = 0
    body_tracking_frames: int = 0
    tracking_restored: bool = False

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "status": self.status,
            "name": self.name,
            "elapsed": round(self.elapsed, 2),
            "frames": self.frames,
            "scans": self.scans,
            "id": self.track_id,
            "text": self.text,
            "box": [round(v, 1) for v in self.box] if self.box else None,
            "message": self.message,
            "moves": self.moves,
            "full_sweeps": self.full_sweeps,
            "exact_name_reads": self.exact_name_reads,
            "exact_nameplates": self.exact_nameplates,
            "body_tracking_frames": self.body_tracking_frames,
        }


class TargetFollower:
    def __init__(
        self,
        live: LiveLocator,
        controls: InputController,
        cfg: FollowConfig | None = None,
        log=print,
        navigator: SemanticNavigator | None = None,
        mapper: SceneMapper | None = None,
    ) -> None:
        self.live = live
        self.controls = controls
        self.cfg = cfg or FollowConfig()
        self.navigator = navigator
        self.mapper = mapper
        self.spatial_tracking = (self.cfg.track_people and isinstance(live, LiveLocator)
                                 and isinstance(mapper, SceneMapper) and mapper.model is not None)
        self.matcher: TargetMatcher | None = None
        self.target_id: int | None = None
        self._pending_id: int | None = None
        self._pending_count = 0
        self._fast_mode = False
        self._relock_yaw = 0.0
        self.verbose = False
        self.guard = None      # 可选：返回 False 表示目标窗口不在前台
        self.stop_check = None  # 可选：返回 True 表示用户要中止
        self.on_phase = None
        self.log = log
        self.frame_size = (live.capture.region.width, live.capture.region.height)
        self._moves: list[str] = []
        self._full_sweeps = 0
        self._exact_name_reads = 0
        self._exact_nameplates = 0
        self._body_tracking_frames = 0
        self._follow_key: str | None = None
        self._last_turn_at = 0.0
        self._next_target_recovery = 0.0
        self._turn_polarity = 1

    # ---------- 基础动作 ----------
    def _check_control(self) -> None:
        if self.stop_check is not None and self.stop_check():
            raise StopRequested("用户按下急停键")
        if self.guard is not None and not self.guard():
            raise WindowLostError("目标窗口不在前台，截到的可能是别的窗口")

    def _scan(self, *, map_keyframe: bool = False, recover_name: bool = False,
              focus: tuple[float, float] | None = None) -> tuple[list[Nameplate], list[TextBox]]:
        self._check_control()
        allow_colored_name = self.matcher.is_verified if self.matcher is not None else None
        now = time.perf_counter()
        if recover_name and now >= self._next_target_recovery:
            self._next_target_recovery = now + 0.45
        else:
            recover_name = False
        frame, plates, candidates = self.live.scan(
            allow_colored_name=allow_colored_name, map_keyframe=map_keyframe, focus=focus,
            target_retry=recover_name, target_suffix=self.matcher.numeric_suffix if self.matcher is not None else None,
            track_name=self.matcher.name if self.spatial_tracking and self.matcher is not None else "")
        self._check_control()
        if frame is not None:
            self.frame_size = (frame.shape[1], frame.shape[0])
        if self.matcher is not None and not self.live.det_only:
            self._exact_name_reads += sum(self.matcher.is_exact(box.text) for box in candidates)
            self._exact_nameplates += sum(self.matcher.is_exact(plate.text) for plate in plates)
        return plates, candidates

    def _rotate(self, degrees: float) -> None:
        self._check_control()
        self._moves.append(f"rotate {degrees:+.0f}°")
        self.controls.rotate(degrees * self._turn_polarity)
        self._last_turn_at = time.time()

    def _move(self, key: str, duration: float) -> None:
        self._check_control()
        self._moves.append(f"move {key} {duration:.2f}s")
        self.controls.tap(key, duration)

    def _match_view(self, deadline: float, *, map_keyframe: bool = False) -> Nameplate | None:
        assert self.matcher is not None
        plates, candidates = self._scan(map_keyframe=map_keyframe, recover_name=True)
        target = self.matcher.match(plates)
        if (target is None or not self.matcher.is_verified(target.text)) and any(
            self.matcher.is_verified(box.text) for box in candidates
        ):
            # 等完整昵称通过轨迹命中要求，再考虑模糊匹配或转向。
            for _ in range(self.live.locator.min_hits - 1):
                if time.time() >= deadline:
                    break
                self._next_target_recovery = 0.0
                plates, candidates = self._scan(recover_name=True)
                target = self.matcher.match(plates)
                if target is not None and self.matcher.is_verified(target.text):
                    break
                if not any(self.matcher.is_verified(box.text) for box in candidates):
                    break
        if self.verbose:
            seen = ", ".join(p.text for p in plates[:5]) or "无"
            self.log(f"  search: {seen}")
        return target

    def _sweep(self, deadline: float, *, finish_circle: bool = False,
               exits: list[tuple[float, float]] | None = None) -> Nameplate | None:
        """Check a full rotation using steps the controller can actually request."""
        spacing = max(12.0, min(90.0, abs(self.cfg.sweep_degrees)))
        minimum_turn = max(12.0, abs(self._turn_estimate(5.0)))
        steps = min(max(4, math.floor(360.0 / minimum_turn)),
                    max(self.cfg.sweep_steps, math.ceil(360.0 / spacing)))
        degrees = math.copysign(360.0 / steps, self.cfg.sweep_degrees or 1.0)
        last_seen_heading = None
        self._moves.append("search: full sweep started")
        for index in range(steps):
            if time.time() >= deadline:
                return None
            target = self._match_view(deadline, map_keyframe=True)
            if target is not None:
                if not finish_circle:
                    return target
                last_seen_heading = index * degrees
                if self.matcher.is_verified(target.text) and time.time() < deadline:
                    confirmed = self._match_view(deadline, map_keyframe=True)
                    if confirmed is not None and self.matcher.is_verified(confirmed.text):
                        self._moves.append("search: target confirmed, ending sweep")
                        return confirmed
            if exits is not None and self.live.last_frame is not None and time.time() < deadline:
                frame = self.live.last_frame
                route = self.navigator.plan(frame, frame, self.cfg.fov_deg, minimum_turn=minimum_turn)
                if route is not None:
                    heading = (index * degrees + route.yaw + 180.0) % 360.0 - 180.0
                    exits.append((route.distance, heading))
            if time.time() >= deadline:
                return None
            self._rotate(degrees)
            time.sleep(min(self.cfg.settle_s, max(0.0, deadline - time.time())))
        self._full_sweeps += 1
        self._moves.append("search: full sweep commanded 360°")
        if last_seen_heading is not None and time.time() < deadline:
            turn = (last_seen_heading + 180.0) % 360.0 - 180.0
            if turn:
                self._rotate(turn)
                time.sleep(min(self.cfg.settle_s, max(0.0, deadline - time.time())))
            if time.time() < deadline:
                return self._match_view(deadline, map_keyframe=True)
        return None

    # ---------- 阶段一：搜索 ----------
    def search(self, deadline: float) -> Nameplate | None:
        self.log("[search] 原地扫视一圈")
        exits = [] if (self.controls.enabled and self.navigator is not None and self.navigator.ready
                       and self.cfg.road_search_steps > 0) else None
        target = self._sweep(deadline, exits=exits)
        if target is not None:
            return target

        if exits and time.time() < deadline:
            _, heading = max(exits, key=lambda exit: (exit[0], -abs(exit[1])))
            self._moves.append(f"search: checking open passage at {heading:+.0f}°")
            if self._turn_estimate(heading):
                self._rotate(heading)
                time.sleep(min(self.cfg.settle_s, max(0.0, deadline - time.time())))
            if time.time() < deadline:
                target = self._match_view(deadline, map_keyframe=True)
                if target is not None:
                    return target
                target, _ = self._search_along_road(deadline)
                if target is not None:
                    return target
                target = self._sweep(deadline)
                if target is not None:
                    return target

        for cycle in range(1, self.cfg.route_cycles + 1):
            self.log(f"[search] 第 {cycle} 轮：沿固定路线移动")
            for key, duration in self.cfg.route:
                if time.time() > deadline:
                    return None
                self._move(str(key), float(duration))
                time.sleep(self.cfg.settle_s)
                target = self._sweep(deadline)
                if target is not None:
                    return target
            # 每轮路线走完，回到起点朝向（左移补回右移、后退补回前进）
            self.log("[search] 回到起点")
        return None

    def _search_near_last_seen(self, deadline: float) -> Nameplate | None:
        """先看当前画面，再查最后方位附近的两侧。"""
        if time.time() >= deadline:
            return None
        target = self._match_view(deadline)
        if target is not None:
            return target

        if self.mapper is not None and self.matcher is not None:
            bearing = self.mapper.tracked_bearing(self.matcher.name, after=self._last_turn_at) if self.spatial_tracking else None
            if bearing is None:
                bearing = self.mapper.bearing(self.matcher.name, after=self._last_turn_at)
            if bearing is not None and abs(bearing - self._relock_yaw) <= 40.0:
                self._relock_yaw = (bearing + self._relock_yaw) / 2.0
                self._moves.append(f"search: mapped bearing {bearing:+.0f}°")
        direction = math.copysign(1.0, self._relock_yaw)
        first = math.copysign(min(60.0, max(30.0, abs(self._relock_yaw))), direction)
        correction = 0.0
        search_ahead = abs(self._relock_yaw) <= self._horizontal_dead_zone()
        if search_ahead:
            target, correction = self._search_along_road(deadline, self._relock_yaw)
            if target is not None:
                return target

        for step, degrees in enumerate((first, -first - direction * 30.0)):
            if time.time() >= deadline:
                return None
            self._rotate(degrees - correction)
            correction = 0.0
            time.sleep(min(self.cfg.settle_s, max(0.0, deadline - time.time())))
            if time.time() >= deadline:
                return None
            target = self._match_view(deadline)
            if target is not None:
                return target
            if step == 1 or not search_ahead:
                heading = first if step == 0 else -direction * 30.0
                target, correction = self._search_along_road(deadline, self._relock_yaw - self._turn_estimate(heading))
                if target is not None:
                    return target
        return None

    def _search_along_road(self, deadline: float, preferred_yaw: float = 0.0) -> tuple[Nameplate | None, float]:
        """Make bounded steps with a confirmed view of the ground and look for the name after each step."""
        correction = 0.0
        navigator = self.navigator if self.navigator is not None and self.navigator.ready else None
        for _ in range(max(0, min(6, int(self.cfg.road_search_steps)))):
            frame = self.live.last_frame
            if frame is None or time.time() >= deadline:
                break
            road = estimate_road(frame) if navigator is None else None
            if navigator is None and road is None:
                break

            self._check_control()
            confirmed_frame = self.live.capture.grab()
            self._check_control()
            if navigator is not None:
                minimum_turn = self._turn_estimate(5.0)
                route = navigator.plan(frame, confirmed_frame, self.cfg.fov_deg, preferred_yaw - correction, minimum_turn)
                if route is None:
                    break
                walking, yaw = route.advance, route.yaw
                mode = "bisenet"
            else:
                confirmed = estimate_road(confirmed_frame)
                if confirmed is None or not road.agrees_with(confirmed):
                    break
                walking = road.straight_ahead and confirmed.straight_ahead
                fw = self.frame_size[0]
                yaw = self._offset_to_yaw((confirmed.far_center - 0.5) * fw, fw)
                mode = "edges"
            self._check_control()
            if time.time() >= deadline:
                break

            if walking:
                duration = min(0.30, self.cfg.move_tap)
                if duration <= 0 or time.time() + duration >= deadline:
                    break
                self._moves.append(f"road: forward ({mode})")
                self._move("W", duration)
            else:
                turn = self._turn_estimate(yaw)
                if correction or abs(turn) < 5.0 or abs(yaw - turn) + 3.0 >= abs(yaw):
                    break
                self._moves.append(f"road: turn ({mode})")
                self._rotate(yaw)
                correction = turn

            time.sleep(min(self.cfg.settle_s, max(0.0, deadline - time.time())))
            if time.time() >= deadline:
                break
            target = self._match_view(deadline)
            if target is not None:
                return target, correction
            if walking and (self.live.last_frame is None or not ground_view_changed(confirmed_frame, self.live.last_frame)):
                break
        return None, correction

    # ---------- 阶段二：跟随 ----------
    def _reacquire(self, plates: list[Nameplate], ref_h: float, last_center: tuple[float, float]) -> Nameplate | None:
        """昵称没识别出来时，用"框高接近 + 离上次位置近"重新接上同一个目标。"""
        best, best_cost = None, 1e9
        for plate in plates:
            h = plate.rect[3]
            if abs(h - ref_h) > max(6.0, 0.3 * ref_h):
                continue
            cx, cy = plate.center
            cost = float(np.hypot(cx - last_center[0], cy - last_center[1]))
            if cost < best_cost:
                best, best_cost = plate, cost
        if best is None:
            return None
        limit = 0.25 * max(self.frame_size[0], self.frame_size[1])
        return best if best_cost <= limit else None

    def _offset_to_yaw(self, offset: float, width: int) -> float:
        half_fov = math.radians(self.cfg.fov_deg) / 2
        return math.degrees(math.atan(2 * offset * math.tan(half_fov) / max(1, width)))

    def _turn_estimate(self, degrees: float) -> float:
        if isinstance(self.controls, OscInputController):
            return self.controls.estimate_rotation(degrees)
        return degrees

    def _horizontal_dead_zone(self) -> float:
        configured = min(self.cfg.aim_dead_px, self.cfg.walk_center_px)
        half_step = self._turn_estimate(5.0) / 2 if isinstance(self.controls, OscInputController) else 0.0
        return max(self._offset_to_yaw(configured, 1920), half_step)

    def _aim(self, plate: Nameplate) -> float:
        """把目标往画面中心转：屏幕偏差 → 角度 → 控制器。"""
        self._check_control()
        cx, cy = plate.center
        fw, fh = self.frame_size
        yaw = self._offset_to_yaw(cx - fw / 2.0, fw)
        turned = 0.0
        if abs(yaw) > self._horizontal_dead_zone():
            deg = math.copysign(min(self.cfg.max_turn_deg, max(5.0, abs(yaw) * self.cfg.aim_gain)), yaw)
            turned = self._turn_estimate(deg)
            if turned:
                self._moves.append(f"turn {turned:+.1f}°")
                self.controls.rotate(deg * self._turn_polarity)
                self._last_turn_at = time.time()

        if not self.cfg.vertical_aim:
            return turned
        err_y = cy - fh * 0.45
        if abs(err_y) > self.cfg.aim_dead_px:
            deg = err_y * (self.cfg.fov_v_deg / max(fh, 1)) * self.cfg.aim_gain
            deg = float(np.clip(deg, -self.cfg.max_turn_deg, self.cfg.max_turn_deg))
            self._moves.append(f"pitch {deg:+.1f}°")
            self.controls.pitch(deg)
        return turned

    def _follow_motion(self, key: str | None) -> None:
        if isinstance(self.controls, OscInputController):
            self.controls.sustain_follow_move(key)
            if key != self._follow_key:
                self._moves.append(f"follow: hold {key}" if key else "follow: release movement")
                self._follow_key = key

    def _distance(self, plate: Nameplate, *, continuous: bool = False, measured_distance: float | None = None) -> None:
        """Maintain distance and allow gentle steering while advancing."""
        fw, fh = self.frame_size
        bearing = self._offset_to_yaw(plate.center[0] - fw / 2.0, fw)
        yaw = abs(bearing)
        centered = yaw <= self._horizontal_dead_zone()
        distance = measured_distance
        if distance is None and self.mapper is not None and self.matcher is not None and self.matcher.is_verified(plate.text):
            distance = self.mapper.player_distance(self.matcher.is_verified, bearing, after=self._last_turn_at)
        advancing = self._follow_key == "W"
        if distance is not None:
            need_advance = distance > (self.cfg.stop_distance_m if advancing else self.cfg.advance_distance_m)
            need_retreat = distance < self.cfg.retreat_distance_m
        else:
            height = plate.rect[3] * 1080 / max(fh, 1)
            forward_height = self.cfg.far_height + (self.cfg.height_hysteresis if advancing else 0.0)
            need_advance = height < min(forward_height, self.cfg.near_height)
            need_retreat = height > self.cfg.near_height
        key = None
        if need_advance and (centered or (continuous and yaw <= 22.0)):
            key = "W"
        elif need_retreat and centered:
            key = "S"
        if continuous:
            self._follow_motion(key)
        elif key:
            self._move(key, self.cfg.move_tap)

    def _pick_target(
        self, plates: list[Nameplate], ref_h: float, last_center: tuple[float, float]
    ) -> tuple[Nameplate | None, str]:
        """完整昵称可以跨屏幕位置重锁。其余线索按轨迹 ID、近似昵称、框尺寸和位置排列。

        转头会让目标在画面上跳很远。位置门槛只用于近似昵称，避免串到附近名字相似的人。
        """
        if not self._fast_mode and self.matcher is not None:
            exact = [plate for plate in plates if self.matcher.is_exact(plate.text)]
            if len(exact) == 1:
                return exact[0], "name"
            if not exact:
                aliases = [plate for plate in plates if self.matcher.is_verified(plate.text)]
                if len(aliases) == 1:
                    return aliases[0], "name"
        if self.target_id is not None:
            for plate in plates:
                if plate.track_id == self.target_id:
                    return plate, "id"

        if self._fast_mode:
            # 只检测不识别时没有文本：只认轨迹 ID，其次靠"框高 + 位置"接力
            if self.target_id is None:
                return None, ""
            return self._reacquire(plates, ref_h, last_center), "size"

        locked = self.target_id is not None
        limit = self.cfg.relock_px_ratio * max(self.frame_size[0], self.frame_size[1])
        best, best_score = None, self.cfg.relock_ratio if locked else self.cfg.match_ratio
        for plate in plates:
            score = self.matcher.score(plate.text) if self.matcher else 0.0
            if score < best_score or (self.matcher is not None and self.matcher.is_verified(plate.text)):
                continue
            if locked:
                dist = float(np.hypot(plate.center[0] - last_center[0], plate.center[1] - last_center[1]))
                if dist > limit:
                    continue
            best, best_score = plate, score
        if best is not None:
            return best, "name"
        return self._reacquire(plates, ref_h, last_center), "size"

    def _recent_track(self) -> Nameplate | None:
        """从跟踪器缓存里取锁定目标最近的位置（用于扛住 OCR 漏检）。"""
        if self.target_id is None:
            return None
        for track in self.live.locator.tracks:
            if track.track_id == self.target_id and track.miss <= self.cfg.track_grace:
                return track
        return None

    def _adopt(self, plate: Nameplate, source: str) -> None:
        """只在"轨迹 ID / 昵称"命中时立刻锁定；靠尺寸重接的要连续确认几帧才认。

        靠尺寸接管前先看对方名字：名字明显是另一个人（相似度低于锁定阈值）就绝不接管，
        否则会出现"跟着跟着变成别人"的情况（实测从 Antimoniker 漂到 NOX）。
        """
        track_id = plate.track_id
        if source in ("id", "name"):
            self.target_id = track_id
            self._pending_id, self._pending_count = None, 0
            return

        text = (plate.text or "").strip()
        if text and self.matcher is not None and self.matcher.score(text) < self.cfg.relock_ratio:
            self._pending_id, self._pending_count = None, 0
            return

        if track_id == self._pending_id:
            self._pending_count += 1
        else:
            self._pending_id, self._pending_count = track_id, 1
        if self._pending_count >= self.cfg.adopt_frames:
            self.log(f"[lock] 昵称暂未识别，按框尺寸连续 {self._pending_count} 帧确认后接上 #{track_id}")
            self.target_id = track_id
            self._pending_id, self._pending_count = None, 0

    def _fresh_verified_plate(self, plates: list[Nameplate], candidates: list[TextBox]) -> Nameplate | None:
        """Require a current OCR read because a tracked plate can carry cached text."""
        matcher = self.matcher
        if self._fast_mode or matcher is None or not plates:
            return None
        verified = [box for box in candidates if box.score >= .65 and matcher.is_verified(box.text)]
        if len(verified) != 1:
            return None
        return matcher.match([
            plate for plate in plates
            if matcher.is_verified(plate.text) and rect_iou(plate.rect, verified[0].rect) >= .5
        ])

    def _body_aim_point(self, track: TrackedTarget, plate: Nameplate) -> Nameplate:
        x, y, w, h = track.rect
        width, height = self.frame_size
        _, _, label_w, label_h = plate.rect
        return Nameplate(((x + w / 2) * width - label_w / 2, (y + h * .35) * height - label_h / 2,
                          label_w, label_h), plate.text, plate.score, track_id=plate.track_id, tag="person-track")

    def follow(self, plate: Nameplate, deadline: float) -> FollowResult:
        if self.on_phase is not None:
            self.on_phase("following")
        if self.matcher is not None and self.matcher.is_verified(plate.text) and not self.matcher.is_exact(plate.text):
            self._moves.append(f"track: matched OCR alias {plate.text}")
        last_center = plate.center
        ref_h = plate.rect[3]
        self.target_id = plate.track_id
        lost = 0
        last_seen_at = time.monotonic()
        last_turn = 0.0
        before_turn = None
        scans = 0
        base_det_only = self.live.det_only
        requires_text = plate.colored
        body_id = None
        body_used_at = 0.
        using_nameplate = False
        confirmed_streak = 0
        tracking_restored = False
        next_identity_check = 0.
        scene_epoch = self.mapper.capture_epoch() if self.spatial_tracking else None
        continuous = isinstance(self.controls, OscInputController) and self.controls.enabled
        if continuous and time.time() < deadline:
            self._check_control()
            self._distance(plate, continuous=True)
        while time.time() < deadline:
            if scene_epoch is not None and self.mapper.capture_epoch() != scene_epoch:
                self._follow_motion(None)
                return self._result(False, "world_changed", plate, scans, "地图或世界实例已变更，跟随已停止")
            # 彩色名牌需要读到完整昵称才能通过颜色筛选。
            force_read = requires_text or last_turn != 0 or lost > 0
            verify = scans % max(1, self.cfg.verify_every) == 0
            fast = self.cfg.det_only_when_locked and not verify
            self.live.det_only = (base_det_only or fast) and not force_read
            self._fast_mode = self.live.det_only
            focus = last_center if not verify and not lost and not last_turn else None
            track_sample, body = (self.mapper.tracked_target(self.matcher.name, after=self._last_turn_at)
                                  if self.spatial_tracking else (0., None))
            observe_body = self.spatial_tracking and time.monotonic() < next_identity_check
            candidates = []
            if observe_body:
                self._check_control()
                frame = self.live.observe_people()
                self._check_control()
                self.frame_size = (frame.shape[1], frame.shape[0])
                time.sleep(min(.04, max(0., deadline - time.time())))
                track_sample, body = self.mapper.tracked_target(self.matcher.name, after=self._last_turn_at)
                plates = []
                if body is None:
                    if body_id is None or track_sample <= body_used_at or track_sample < self._last_turn_at:
                        continue
                    # A new body miss triggers an identity scan without waiting out the normal interval.
                    next_identity_check = 0.
            else:
                if self.spatial_tracking:
                    self.live.det_only = self._fast_mode = False
                plates, candidates = self._scan(focus=focus if body is not None or not self.spatial_tracking else None,
                                               recover_name=lost > 0 or body_id is not None, map_keyframe=body is not None)
                if self.spatial_tracking:
                    track_sample, body = self.mapper.tracked_target(self.matcher.name, after=self._last_turn_at)
                    next_identity_check = time.monotonic() + (self.cfg.identity_check_s if body is not None else .38)
            scans += 1
            if body is not None and body.observed_at <= body_used_at:
                continue
            fresh_plate = self._fresh_verified_plate(plates, candidates)
            if body is not None:
                scene_epoch = body.generation
                using_nameplate = False
                if body_id != body.id:
                    self._moves.append(f"track: bound person #{body.id}")
                body_id, body_used_at = body.id, body.observed_at
                self._body_tracking_frames += 1
                # Retain genuine OCR geometry for reporting and use the person for steering.
                if fresh_plate is not None:
                    plate = fresh_plate
                    self._adopt(plate, "name")
                target, source = self._body_aim_point(body, plate), "person"
            elif body_id is not None:
                body_used_at = max(body_used_at, track_sample)
                target, source = (fresh_plate, "name") if fresh_plate is not None else (None, "")
                if target is not None and not using_nameplate:
                    self._moves.append(f"track: fresh nameplate #{target.track_id} while person #{body_id} is missing")
                    using_nameplate = True
            else:
                target, source = self._pick_target(plates, ref_h, last_center)
            if target is not None:
                if source == "name" and target.track_id != self.target_id:
                    self._moves.append(f"track: reidentified #{self.target_id} -> #{target.track_id}")
                if source != "person":
                    self._adopt(target, source)
                if source == "size" and self.target_id is not None and target.track_id != self.target_id:
                    # 仅靠名字框尺寸推断出的新轨迹，经确认后才跟随。
                    target = None

            confirmed_streak = confirmed_streak + 1 if target is not None and (
                source == "person" or target is fresh_plate
            ) else 0
            tracking_restored = tracking_restored or confirmed_streak >= 3

            if target is None:
                lost += 1
                age = time.monotonic() - last_seen_at
                if body_id is not None or lost > 1 or last_turn or age > 0.30 or self._follow_key != "W":
                    self._follow_motion(None)
                if before_turn is not None and self.live.last_frame is not None and lost <= 2:
                    actual_turn = estimate_camera_yaw(before_turn, self.live.last_frame, self.cfg.fov_deg)
                    if actual_turn is not None:
                        before_turn = None
                        self._moves.append(f"turn: requested {last_turn:+.1f}°, observed {actual_turn:+.1f}°")
                        opposite = last_turn * actual_turn < 0 and 10.0 <= abs(actual_turn) <= abs(last_turn) + 16.0
                        if opposite and self._turn_polarity == 1 and time.time() < deadline:
                            self._turn_polarity = -1
                            self._moves.append("turn: measured opposite direction, correcting")
                            self._rotate(-actual_turn)
                            time.sleep(min(self.cfg.follow_settle_s, max(0.0, deadline - time.time())))
                            last_turn = 0.0
                            continue
                        last_turn = actual_turn
                if self.verbose:
                    self.log(f"  scan {scans}: 等待重新检出（{lost} 帧 / {age:.2f}s）")
                if lost >= self.cfg.lost_limit and age >= self.cfg.lost_grace_s and (body_id is not None or self._recent_track() is None):
                    fw = self.frame_size[0]
                    predicted_dx = float(np.clip(plate.vx * min(age, 0.6), -0.28 * fw, 0.28 * fw))
                    self._relock_yaw = self._offset_to_yaw(last_center[0] + predicted_dx - fw / 2.0, fw) - last_turn
                    identity = f"person #{body_id}" if body_id is not None else f"nameplate #{self.target_id}"
                    self._moves.append(f"track: lost {identity} after {lost} misses ({age:.2f}s)")
                    result = self._result(False, "lost", plate, scans, "跟丢：连续多帧未找到目标")
                    result.tracking_restored = tracking_restored
                    return result
                continue

            lost = 0
            if source != "person":
                plate = target
            last_seen_at = time.monotonic()
            requires_text = requires_text or plate.colored
            ref_h = 0.8 * ref_h + 0.2 * plate.rect[3]
            last_center = target.center
            if self.verbose:
                fw = self.frame_size[0]
                self.log(
                    f"  scan {scans}: #{plate.track_id} {plate.text!r} cx={plate.center[0]:.0f} "
                    f"err={plate.center[0] - fw / 2:+.0f}px h={plate.rect[3]:.0f} 依据={source}"
                )
            distance = body.distance if body is not None else None
            aim_only = using_nameplate and source == "name"
            if aim_only:
                self._follow_motion(None)
            elif continuous:
                self._distance(target, continuous=True, measured_distance=distance)
            last_turn = self._aim(target)
            before_turn = self.live.last_frame if continuous and last_turn else None
            if last_turn:
                time.sleep(min(self.cfg.follow_settle_s, max(0.0, deadline - time.time())))
            elif not continuous and not aim_only:
                self._distance(target, measured_distance=distance)
        self._follow_motion(None)
        return self._result(True, "timeout", plate, scans, "跟随到时，目标一直在视野内")

    # ---------- 对外入口 ----------
    def run(self, name: str, max_seconds: float | None = None) -> FollowResult:
        start = time.time()
        self.matcher = TargetMatcher(name, self.cfg.match_ratio, self.cfg.ocr_name_aliases.get(name))
        self.target_id = None
        self._pending_id, self._pending_count = None, 0
        self._relock_yaw = 0.0
        self._moves.clear()
        self._full_sweeps = 0
        self._exact_name_reads = 0
        self._exact_nameplates = 0
        self._body_tracking_frames = 0
        self._last_turn_at = 0.0
        self._next_target_recovery = 0.0
        self._turn_polarity = 1
        if self.navigator is not None:
            self.navigator.last = None
        # follow_seconds <= 0 表示一直跟，直到用户按急停
        endless = not self.cfg.follow_seconds or self.cfg.follow_seconds <= 0
        if max_seconds is not None:
            budget = float(max_seconds)
        elif endless:
            budget = float("inf")
        else:
            budget = self.cfg.search_seconds + self.cfg.follow_seconds
        deadline = start + budget

        if self.controls.enabled and not self.controls.focus():
            return FollowResult(False, "error", name, 0.0, 0, 0, message="目标窗口未在前台")

        base_det_only = self.live.det_only
        follow_span = float("inf") if endless else self.cfg.follow_seconds
        try:
            if self.on_phase is not None:
                self.on_phase("searching")
            self.live.det_only = False
            search_deadline = min(deadline, time.time() + self.cfg.search_seconds)
            target = self._match_view(search_deadline)
            if target is not None:
                self.log(f"[lock] 当前画面已找到：{target.text} (#{target.track_id})")
            else:
                target = self.search(search_deadline)
                if target is None:
                    return FollowResult(
                        False, "not_found", name, time.time() - start, self.live.frames, 0,
                        message="搜索结束仍未找到目标", moves=list(self._moves), full_sweeps=self._full_sweeps,
                        exact_name_reads=self._exact_name_reads, exact_nameplates=self._exact_nameplates,
                    )
                self.log(f"[lock] 搜索中找到：{target.text} (#{target.track_id})")

            follow_deadline = min(deadline, time.time() + follow_span)
            self.live.det_only = base_det_only
            result = self.follow(target, follow_deadline)
            # 跟丢（目标拐弯/被人挡住）→ 再来一轮搜索，而不是直接结束
            tries = max(0, self.cfg.relock_retries)
            completed_final_search = False
            while result.status == "lost" and not completed_final_search and time.time() < deadline:
                self.log(f"[follow] 跟丢了，剩余 {tries} 次局部重找")
                if self.on_phase is not None:
                    self.on_phase("reacquiring")
                self.live.det_only = False
                search_deadline = min(deadline, time.time() + self.cfg.search_seconds)
                if tries:
                    tries -= 1
                    target = self._search_near_last_seen(search_deadline)
                    if target is None:
                        target = self.search(search_deadline)
                else:
                    completed_final_search = True
                    target = self._sweep(search_deadline, finish_circle=True)
                if target is None:
                    result.message = "跟丢后重新搜索也没找到"
                    break
                self.log(f"[lock] 重新找到：{target.text} (#{target.track_id})")
                self.live.det_only = base_det_only
                result = self.follow(target, min(deadline, time.time() + follow_span))
                if result.status == "lost" and result.tracking_restored:
                    # Sustained tracking separates loss episodes. A fleeting reacquisition still uses up a retry.
                    tries = max(0, self.cfg.relock_retries)
                    completed_final_search = False
                    self._moves.append("search: follow restored, renewed reacquisition attempts")
        except WindowLostError as exc:
            self.controls.release_all()
            return FollowResult(
                False, "error", name, time.time() - start, self.live.frames, 0,
                message=str(exc), moves=list(self._moves), full_sweeps=self._full_sweeps,
                exact_name_reads=self._exact_name_reads, exact_nameplates=self._exact_nameplates,
            )
        except StopRequested as exc:
            self.controls.release_all()
            return FollowResult(
                False, "aborted", name, time.time() - start, self.live.frames, 0,
                message=str(exc), moves=list(self._moves), full_sweeps=self._full_sweeps,
                exact_name_reads=self._exact_name_reads, exact_nameplates=self._exact_nameplates,
            )
        finally:
            self._follow_motion(None)
            self.live.det_only = base_det_only

        result.elapsed = time.time() - start
        result.frames = self.live.frames
        result.moves = list(self._moves)
        result.full_sweeps = self._full_sweeps
        result.exact_name_reads = self._exact_name_reads
        result.exact_nameplates = self._exact_nameplates
        result.body_tracking_frames = self._body_tracking_frames
        return result

    def _result(self, ok: bool, status: str, plate: Nameplate, scans: int, message: str) -> FollowResult:
        return FollowResult(
            ok=ok,
            status=status,
            name=self.matcher.name if self.matcher else "",
            elapsed=0.0,
            frames=self.live.frames,
            scans=scans,
            track_id=plate.track_id,
            box=plate.rect,
            text=plate.text,
            message=message,
        )
