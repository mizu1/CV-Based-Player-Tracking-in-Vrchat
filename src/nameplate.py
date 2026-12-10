"""把通用 OCR 结果收敛成 VRChat 名字框，并做帧间跟踪。

VRChat 名字板特征：
  * 纯文字 + 深色描边，无底板，默认水平书写
  * 高度随距离变化（近距离 ~40px，远处 ~12px @1080p）
  * 宽高比通常 1.5 ~ 8，字符数一般不超过 24
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from .filters import ScreenGate
from .ocr_engine import TextBox

__all__ = ["Nameplate", "NameplateLocator", "rect_iou"]


@dataclass(eq=False)
class Nameplate:
    rect: tuple[float, float, float, float]  # x, y, w, h（原图/屏幕像素）
    text: str
    score: float
    track_id: int = -1
    hits: int = 1
    miss: int = 0
    still: int = 0  # 位置与文本连续未变化的帧数（识别 HUD 用）
    bg_lock: int = 0  # 连续"跟随背景一起动"的帧数（识别世界招牌用）
    vx: float = 0.0  # 屏幕速度（像素/秒），用于运动跟踪
    vy: float = 0.0
    ts: float = 0.0  # 最近一次命中的时间戳
    tag: str = "primary"
    colored: bool = False

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.rect
        return x + w / 2.0, y + h / 2.0

    def to_dict(self) -> dict:
        x, y, w, h = self.rect
        return {
            "id": self.track_id,
            "text": self.text,
            "score": round(float(self.score), 4),
            "x": round(float(x), 1),
            "y": round(float(y), 1),
            "w": round(float(w), 1),
            "h": round(float(h), 1),
            "cx": round(float(x + w / 2), 1),
            "cy": round(float(y + h / 2), 1),
            "hits": self.hits,
            "still": self.still,
            "bg_lock": self.bg_lock,
            "vx": round(float(self.vx), 1),
            "vy": round(float(self.vy), 1),
            "speed": round(float((self.vx**2 + self.vy**2) ** 0.5), 1),
            "tag": self.tag,
        }


def rect_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x1 - x0), max(0.0, y1 - y0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


_EDGE_CHARS = " \t_-—–|/\\~`'\".,:;·•*#!?()[]{}<>"


def _core_text(text: str) -> str:
    """去掉首尾装饰符（VRChat 昵称常带 _ | ~ 等），用于长度与有效性判定。"""
    return text.strip(_EDGE_CHARS)


def _text_like_ratio(text: str) -> float:
    """有效字符（字母/数字/CJK）占比，用于剔除符号噪声。"""
    if not text:
        return 0.0
    valid = sum(1 for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
    return valid / len(text)


def _union_points(boxes: list[TextBox]) -> np.ndarray:
    pts = np.vstack([b.points for b in boxes])
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


class NameplateLocator:
    """过滤 + 同行合并 + 跟踪，输出稳定的名字框列表。"""

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = dict(cfg or {})
        self.min_height = float(cfg.get("min_height", 10))
        self.max_height = float(cfg.get("max_height", 120))
        self.target_min_height = min(self.min_height, float(cfg.get("target_min_height", 7)))
        self.target_max_height = max(self.max_height, float(cfg.get("target_max_height", 240)))
        self.min_aspect = float(cfg.get("min_aspect", 1.15))
        self.max_aspect = float(cfg.get("max_aspect", 12.0))
        self.min_score = float(cfg.get("min_score", 0.55))
        self.max_chars = int(cfg.get("max_chars", 24))
        self.min_text_like = float(cfg.get("min_text_like", 0.7))
        self.merge_gap_ratio = float(cfg.get("merge_gap_ratio", 0.7))
        self.merge_height_ratio = float(cfg.get("merge_height_ratio", 0.75))
        self.require_outline = bool(cfg.get("require_outline", False))
        self.min_bright_frac = float(cfg.get("min_bright_frac", 0.04))
        self.min_dark_frac = float(cfg.get("min_dark_frac", 0.05))

        track_cfg = dict(cfg.get("tracking") or {})
        self.iou_thresh = float(track_cfg.get("iou_thresh", 0.2))
        self.max_age = int(track_cfg.get("max_age", 12))
        self.min_hits = int(cfg.get("min_hits", 2))

        self.gate = ScreenGate(cfg)
        self._frame_size: tuple[int, int] | None = None
        self._tracks: list[Nameplate] = []
        self._next_id = 1

    def reset_tracking(self) -> None:
        self._tracks.clear()
        self.gate.reset_motion()

    # ---------- 每帧调用一次 ----------
    def set_frame(self, frame: np.ndarray) -> float:
        """登记当前帧（尺寸 + 相机位移），HUD/ROI 过滤依赖它。"""
        self._frame_size = (frame.shape[1], frame.shape[0])
        return self.gate.observe(frame)

    # ---------- 单帧候选 ----------
    def geometry_filter(self, boxes: list[TextBox], *, named_target: bool = False) -> list[TextBox]:
        """只按几何特征筛选（不需要识别结果），在识别前用来砍掉绝大多数无关文本框。"""
        kept: list[TextBox] = []
        lower = self.target_min_height if named_target else self.min_height
        upper = self.target_max_height if named_target else self.max_height
        for box in boxes:
            _, h = box.size
            if h < lower or h > upper:
                continue
            if not (self.min_aspect <= box.aspect <= self.max_aspect):
                continue
            if self._frame_size and self.gate.reject(box.rect, self._frame_size):
                continue
            kept.append(box)
        return self._merge_lines(kept)

    def finalize(
        self,
        boxes: list[TextBox],
        image: np.ndarray | None = None,
        require_text: bool = True,
        *,
        allow_colored_name: Callable[[str], bool] | None = None,
    ) -> list[Nameplate]:
        """对候选框做最终判定并更新跟踪；require_text=False 时只按几何输出坐标。"""
        plates: list[Nameplate] = []
        for box in boxes:
            w, h = box.size
            text = box.text.strip()
            verified = require_text and allow_colored_name is not None and allow_colored_name(text)
            lower = self.target_min_height if verified else self.min_height
            upper = self.target_max_height if verified else self.max_height
            if not lower <= h <= upper:
                continue
            if require_text:
                core = _core_text(text)
                if box.score < self.min_score:
                    continue
                if not core or len(core) > self.max_chars:
                    continue
                if _text_like_ratio(core) < self.min_text_like:
                    continue
                if self.gate.reject_text(core):
                    continue
            colored = image is not None and self.gate.reject_color(image, box.rect)
            if colored and not verified:
                continue
            if image is not None and self.require_outline and not self._has_outline(image, box):
                continue
            x, y, _, _ = box.rect
            plates.append(Nameplate((x, y, w, h), text, box.score, tag=box.tag, colored=colored))

        updated = self.update(plates)
        out = [p for p in updated if p.hits >= self.min_hits]
        if self.gate.drop_static:  # 相机在动却完全不动 → HUD
            out = [p for p in out if p.still < self.gate.still_frames]
        if self.gate.bg_check_active:  # 位移与背景一致 → 世界里的招牌/贴图
            out = [p for p in out if p.bg_lock < self.gate.bg_frames]
        return out

    def candidates(
        self,
        boxes: list[TextBox],
        image: np.ndarray | None = None,
        require_text: bool = True,
    ) -> list[Nameplate]:
        return self.finalize(self.geometry_filter(boxes), image, require_text)

    def _merge_lines(self, boxes: list[TextBox]) -> list[TextBox]:
        """把同一行被切开的文本框（如 "Dmitry"+"Volkov"）合并成一个名字框。"""
        if len(boxes) <= 1:
            return boxes
        boxes = sorted(boxes, key=lambda b: (b.rect[1], b.rect[0]))
        used = [False] * len(boxes)
        groups: list[list[TextBox]] = []
        for i, box in enumerate(boxes):
            if used[i]:
                continue
            group = [box]
            used[i] = True
            changed = True
            while changed:
                changed = False
                gx0, gy0, gw, gh = self._group_rect(group)
                for j, other in enumerate(boxes):
                    if used[j]:
                        continue
                    ox, oy, ow, oh = other.rect
                    # 字高要接近（名字被切开的碎片高度一致；相邻的世界文字常差很多）
                    if min(gh, oh) / max(gh, oh) < self.merge_height_ratio:
                        continue
                    v_overlap = min(gy0 + gh, oy + oh) - max(gy0, oy)
                    if v_overlap < 0.6 * min(gh, oh):
                        continue
                    gap = max(ox, gx0) - min(ox + ow, gx0 + gw)
                    if gap > self.merge_gap_ratio * max(gh, oh):
                        continue
                    # 基线必须基本对齐，否则是上下两行/相邻物体
                    if abs((oy + oh / 2) - (gy0 + gh / 2)) > 0.3 * max(gh, oh):
                        continue
                    group.append(other)
                    used[j] = True
                    changed = True
            groups.append(group)

        merged: list[TextBox] = []
        for group in groups:
            group.sort(key=lambda b: b.rect[0])
            best = max(group, key=lambda b: b.score)
            text = " ".join(b.text for b in group)
            merged.append(TextBox(_union_points(group), text, best.score, best.tag))
        return merged

    @staticmethod
    def _group_rect(group: list[TextBox]) -> tuple[float, float, float, float]:
        pts = np.vstack([b.points for b in group])
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        return x0, y0, float(pts[:, 0].max()) - x0, float(pts[:, 1].max()) - y0

    @staticmethod
    def _has_outline(image: np.ndarray, box: TextBox) -> bool:
        """名字板是亮色文字 + 深色描边：亮像素和暗像素都要占到一定比例。"""
        x, y, w, h = box.rect
        pad = int(max(2, h * 0.25))
        x0 = max(0, int(x) - pad)
        y0 = max(0, int(y) - pad)
        x1 = min(image.shape[1], int(x + w) + pad)
        y1 = min(image.shape[0], int(y + h) + pad)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False
        crop = image[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bright = float((gray > 150).mean())
        dark = float((gray < 70).mean())
        return bright >= 0.02 and dark >= 0.10

    # ---------- 跟踪 ----------
    def update(self, detections: list[Nameplate]) -> list[Nameplate]:
        # 先按整帧位移平移所有历史轨迹：相机一转，框会跳几百像素，IoU 直接失效
        screen_rects = {id(track): track.rect for track in self._tracks}  # 补偿前的屏幕位置
        mx, my = self.gate.move
        if abs(mx) > 0.5 or abs(my) > 0.5:
            for track in self._tracks:
                x, y, w, h = track.rect
                track.rect = (x + mx, y + my, w, h)

        for track in self._tracks:
            track.miss += 1

        unmatched = list(range(len(detections)))
        now = time.perf_counter()

        # 第一轮：IoU 匹配（位置几乎不变）
        for track in self._tracks:
            best_i, best_iou = -1, self.iou_thresh
            for i in unmatched:
                iou = rect_iou(track.rect, detections[i].rect)
                if iou > best_iou:
                    best_i, best_iou = i, iou
            if best_i >= 0:
                self._apply(track, detections[best_i], now, screen_rects[id(track)])
                unmatched.remove(best_i)

        # 第二轮：按速度预测位置匹配 —— 角色快速移动 / 中间漏检几帧也能续上同一个 ID
        for track in self._tracks:
            if track.miss == 0:
                continue
            dt = max(0.0, now - track.ts)
            speed = (track.vx**2 + track.vy**2) ** 0.5
            pred_cx = track.rect[0] + track.rect[2] / 2 + track.vx * dt
            pred_cy = track.rect[1] + track.rect[3] / 2 + track.vy * dt
            # 允许的搜索半径：与目标尺寸、移动速度、丢帧时长相关
            radius = max(40.0, 1.1 * max(track.rect[2], track.rect[3])) + 0.5 * speed * dt
            best_i, best_d = -1, radius
            for i in unmatched:
                cx, cy = detections[i].center
                dist = float(np.hypot(cx - pred_cx, cy - pred_cy))
                if dist < best_d:
                    best_i, best_d = i, dist
            if best_i >= 0:
                self._apply(track, detections[best_i], now, screen_rects[id(track)])
                unmatched.remove(best_i)

        for i in unmatched:
            det = detections[i]
            det.track_id = self._next_id
            det.ts = now
            det.vx, det.vy = 0.0, 0.0
            self._next_id += 1
            self._tracks.append(det)

        self._tracks = [t for t in self._tracks if t.miss <= self.max_age]
        return detections

    def _apply(
        self, track: Nameplate, det: Nameplate, now: float, screen_rect: tuple[float, float, float, float]
    ) -> None:
        """把一次检测并入轨迹：更新静止计数、速度、视差计数与对外字段。

        screen_rect 是相机补偿前的屏幕位置（判 HUD 用），track.rect 已补偿过（算目标自身运动用）。
        """
        px, py, pw, ph = screen_rect
        ox, oy, ow, oh = track.rect
        nx, ny, nw, nh = det.rect
        moved = max(abs(nx - px), abs(ny - py), abs(nw - pw), abs(nh - ph))
        track.still = track.still + 1 if (moved <= self.gate.still_px and det.text == track.text) else 0

        dt = now - track.ts if track.ts > 0 else 0.0
        if dt > 1e-3:
            ivx = (nx + nw / 2 - (ox + ow / 2)) / dt
            ivy = (ny + nh / 2 - (oy + oh / 2)) / dt
            track.vx = 0.5 * track.vx + 0.5 * ivx
            track.vy = 0.5 * track.vy + 0.5 * ivy
        track.ts = now

        track.rect = det.rect
        track.hits += 1
        track.miss = 0
        if det.score > track.score or not track.text:
            track.text, track.score, track.tag = det.text, det.score, det.tag

        if self.gate.bg_check_active:
            residual = self.gate.bg_residual((px + pw / 2, py + ph / 2), (nx + nw / 2, ny + nh / 2))
            locked = residual is not None and residual <= self.gate.bg_tolerance
            track.bg_lock = track.bg_lock + 1 if locked else 0
        else:
            track.bg_lock = 0

        det.track_id = track.track_id
        det.hits, det.miss = track.hits, 0
        det.text, det.score = track.text, track.score
        det.still, det.bg_lock = track.still, track.bg_lock
        det.vx, det.vy, det.ts = track.vx, track.vy, track.ts

    def locate(self, boxes: list[TextBox], image: np.ndarray | None = None) -> list[Nameplate]:
        """完整单帧流程：几何筛选 → （调用方已识别）→ 文本判定 → 跟踪。"""
        return self.finalize(self.geometry_filter(boxes), image)

    @property
    def tracks(self) -> list[Nameplate]:
        return list(self._tracks)
