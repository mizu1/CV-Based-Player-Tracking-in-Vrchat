"""名字框过滤：HUD 区域、ROI、文本模式、静止 HUD、彩色贴图、背景锁定。

思路与依据（均在真实 VRChat 画面上量过）：
  * HUD（Esc/Tab/功能图标）永远贴在屏幕固定角落 —— 归一化区域直接排除，零延迟。
  * HUD 残留：相机在动（相位相关测得位移）却位置/文本纹丝不动 → 判为 HUD。
  * 世界招牌/LOGO 是"贴图"：字形像素是彩色的（实测饱和度 127 vs 名字 0~13）；
    并且它焊在世界坐标上 —— 相机一动，它就精确跟随背景位移，而玩家名字挂在角色上，
    位移与背景不一致（视差）。用 LK 光流 + 相似变换估背景运动，再算残差即可区分。
  * 相机完全静止时不做运动类判定（否则站桩玩家会被一起误杀）。
"""

from __future__ import annotations

import re

import cv2
import numpy as np

__all__ = ["ScreenGate", "BackgroundFlow", "estimate_camera_yaw"]


def estimate_camera_yaw(before: np.ndarray, after: np.ndarray, fov: float) -> float | None:
    """Estimate a short horizontal camera turn from stationary scene features."""
    width, height = 480, 270
    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[:85, :85] = 0
    mask[:100, -110:] = 0
    mask[-16:, :] = 0
    mask[height // 2 - 9:height // 2 + 9, width // 2 - 9:width // 2 + 9] = 0
    detector = cv2.SIFT_create(nfeatures=440, contrastThreshold=0.022)
    features = []
    for frame in (before, after):
        gray = cv2.cvtColor(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        features.append(detector.detectAndCompute(cv2.equalizeHist(gray), mask))
    (previous, desc_a), (current, desc_b) = features
    if desc_a is None or desc_b is None or len(desc_b) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.73 * pair[1].distance]
    if len(matches) < 16:
        return None
    source = np.array([previous[m.queryIdx].pt for m in matches])
    result = np.array([current[m.trainIdx].pt for m in matches])
    focal = width / (2 * np.tan(np.deg2rad(np.clip(fov, 35, 150)) / 2))
    angles = np.rad2deg(np.arctan2(source[:, 0] - width / 2, focal)
                       - np.arctan2(result[:, 0] - width / 2, focal))
    center = np.median(angles)
    inliers = np.abs(angles - center) <= 3.0
    if inliers.sum() < max(16, len(matches) * 0.58) or np.any(np.ptp(source[inliers], axis=0) < (90, 46)):
        return None
    return float(np.median(angles[inliers]))


class BackgroundFlow:
    """估计背景的相似变换（平移+旋转+缩放），用于判断"谁焊在世界上"。"""

    def __init__(self, size: tuple[int, int] = (480, 270), max_features: int = 150) -> None:
        self.size = size
        self.max_features = max_features
        self.motion = 0.0  # 背景位移（全分辨率像素）
        self.affine: np.ndarray | None = None  # 2x3，上一帧 → 当前帧
        self.scale = 1.0
        self._prev: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(cv2.resize(frame, self.size), cv2.COLOR_BGR2GRAY)
        self.scale = w / float(self.size[0])

        if self._prev is None:
            self._prev = gray
            self.affine = None
            self.motion = 0.0
            return

        pts = cv2.goodFeaturesToTrack(self._prev, self.max_features, 0.01, 7)
        if pts is None or len(pts) < 15:
            self.affine = None
            self.motion = 0.0
            self._prev = gray
            return

        nxt, status, _err = cv2.calcOpticalFlowPyrLK(self._prev, gray, pts, None)
        keep = status.reshape(-1) == 1
        if keep.sum() < 15:
            self.affine = None
            self.motion = 0.0
            self._prev = gray
            return

        src = pts.reshape(-1, 2)[keep]
        dst = nxt.reshape(-1, 2)[keep]
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=600, confidence=0.995
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 12:
            self.affine = None
            self.motion = 0.0
        else:
            # 只用背景（占多数）的内点：RANSAC 会把运动一致的最大群体当模型
            self.affine = matrix.astype(np.float32)
            self.motion = float(np.hypot(matrix[0, 2], matrix[1, 2])) * self.scale
        self._prev = gray

    def predict(self, point: tuple[float, float]) -> tuple[float, float] | None:
        """按背景运动预测点在新一帧的位置（返回全分辨率坐标）。"""
        if self.affine is None:
            return None
        x, y = point[0] / self.scale, point[1] / self.scale
        m = self.affine
        return (m[0, 0] * x + m[0, 1] * y + m[0, 2]) * self.scale, (
            m[1, 0] * x + m[1, 1] * y + m[1, 2]
        ) * self.scale


class ScreenGate:
    def __init__(self, cfg: dict | None = None) -> None:
        cfg = dict(cfg or {})
        self.zones = [tuple(float(v) for v in z) for z in (cfg.get("exclude_zones") or [])]
        roi = cfg.get("roi") or None
        self.roi = tuple(float(v) for v in roi) if roi else None
        self.min_text_len = int(cfg.get("min_text_len", 2))
        max_len = int(cfg.get("max_text_len", 0))
        self.max_text_len = max_len if max_len > 0 else None
        self.drop_patterns = [re.compile(p) for p in (cfg.get("drop_text_patterns") or [])]

        static_cfg = dict(cfg.get("static_ui") or {})
        self.static_enabled = bool(static_cfg.get("enabled", True))
        self.still_px = float(static_cfg.get("still_px", 2.5))
        self.still_frames = int(static_cfg.get("still_frames", 6))
        self.motion_threshold = float(static_cfg.get("motion_threshold", 1.2))

        color_cfg = dict(cfg.get("color") or {})
        self.color_enabled = bool(color_cfg.get("enabled", True))
        self.max_sat_ratio = float(color_cfg.get("max_sat_ratio", 0.45))
        self.min_glyph_value = float(color_cfg.get("min_glyph_value", 45))

        bg_cfg = dict(cfg.get("background_locked") or {})
        self.bg_enabled = bool(bg_cfg.get("enabled", True))
        self.bg_min_motion = float(bg_cfg.get("min_motion", 4.0))
        self.bg_tolerance = float(bg_cfg.get("tolerance", 2.5))
        self.bg_frames = int(bg_cfg.get("frames", 4))

        self.reset_motion()

    def reset_motion(self) -> None:
        self.flow = BackgroundFlow()
        self.motion = 0.0
        self.move = (0.0, 0.0)  # 整帧位移（全分辨率像素），用于预测轨迹位置
        self._prev_small: np.ndarray | None = None

    # ---------- 每帧调用一次 ----------
    def observe(self, frame: np.ndarray) -> float:
        h, w = frame.shape[:2]
        small = cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        if self._prev_small is not None:
            (dx, dy), _response = cv2.phaseCorrelate(self._prev_small, small)
            self.move = (dx * (w / 480.0), dy * (h / 270.0))
            self.motion = float(np.hypot(*self.move))
        else:
            self.move = (0.0, 0.0)
        self._prev_small = small
        self.flow.update(frame)
        return self.motion

    @property
    def camera_moving(self) -> bool:
        return self.motion >= self.motion_threshold

    @property
    def drop_static(self) -> bool:
        """只有相机确实在动时，才敢把"完全静止"的框判成 HUD。"""
        return self.static_enabled and self.camera_moving

    @property
    def bg_check_active(self) -> bool:
        return self.bg_enabled and self.flow.affine is not None and self.flow.motion >= self.bg_min_motion

    def bg_residual(
        self, prev_center: tuple[float, float], cur_center: tuple[float, float]
    ) -> float | None:
        """框的实际位移与"背景位移"之差（像素）；接近 0 说明它跟着世界一起动。"""
        predicted = self.flow.predict(prev_center)
        if predicted is None:
            return None
        return float(np.hypot(cur_center[0] - predicted[0], cur_center[1] - predicted[1]))

    # ---------- 框级判定 ----------
    def reject(self, rect: tuple[float, float, float, float], frame_size: tuple[int, int]) -> bool:
        x, y, w, h = rect
        fw, fh = frame_size
        cx, cy = (x + w / 2) / max(fw, 1), (y + h / 2) / max(fh, 1)
        if self.roi and not (self.roi[0] <= cx <= self.roi[2] and self.roi[1] <= cy <= self.roi[3]):
            return True
        for zone in self.zones:
            if zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]:
                return True
        return False

    def reject_text(self, text: str) -> bool:
        t = text.strip()
        if len(t) < self.min_text_len:
            return True
        if self.max_text_len and len(t) > self.max_text_len:
            return True
        return any(p.search(t) for p in self.drop_patterns)

    def reject_color(self, frame: np.ndarray, rect: tuple[float, float, float, float]) -> bool:
        """VRChat 名字是白/灰字形；彩色字形基本是场景贴图（LOGO、招牌）。"""
        if not self.color_enabled:
            return False
        x, y, w, h = rect
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(frame.shape[1], int(x + w)), min(frame.shape[0], int(y + h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return False
        crop = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2].astype(np.float32)
        if float(value.max()) < self.min_glyph_value:
            return False
        threshold = float(np.percentile(value, 92))  # 最亮的 8% ≈ 笔画中心
        mask = value >= max(threshold, self.min_glyph_value)
        if mask.sum() < 12:
            return False
        sat = hsv[:, :, 1][mask]
        return float((sat > 90).mean()) > self.max_sat_ratio
