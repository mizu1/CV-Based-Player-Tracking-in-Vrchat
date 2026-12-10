"""Estimate a short corridor from visible ground boundaries in a game frame."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


_WIDTH = 320
_HEIGHT = 180
_FAR = 108
_NEAR = 154


@dataclass(frozen=True)
class Road:
    far_left: float
    far_right: float
    near_center: float
    forward_surface: bool

    @property
    def far_center(self) -> float:
        return (self.far_left + self.far_right) / 2

    @property
    def straight_ahead(self) -> bool:
        margin = (self.far_right - self.far_left) * 0.18
        return self.forward_surface and self.far_left + margin <= 0.5 <= self.far_right - margin

    def agrees_with(self, other: Road) -> bool:
        return max(abs(self.far_left - other.far_left), abs(self.far_right - other.far_right),
                   abs(self.near_center - other.near_center)) <= 0.06


def _check_surface(lab: np.ndarray, left: tuple[float, float], right: tuple[float, float], far_y: int) -> tuple[bool, bool]:
    """A corridor should have a continuous interior leading from the visible near floor."""
    rows = np.arange(far_y, _NEAR + 1, 2)
    depth = (rows - far_y) / (_NEAR - far_y)
    start = left[0] + depth * (left[1] - left[0])
    end = right[0] + depth * (right[1] - right[0])
    cols = (start[:, None] + (end - start)[:, None] * np.linspace(0.22, 0.78, 13)).astype(int)
    band = lab[rows[:, None], cols].astype(np.float32)
    floor = np.median(band[-4:], axis=(0, 1))
    if floor[0] < 27:
        return False, False
    coverage = (np.linalg.norm(band - floor, axis=2) <= 27).mean(axis=1)
    if np.mean(coverage >= 0.69) < 0.92 or np.any(coverage < 0.46):
        return False, False

    # Check the area the character would actually walk into, even if the corridor is offset.
    ahead_cols = (_WIDTH / 2 + (9 + 13 * depth[:, None]) * np.linspace(-1, 1, 11)).astype(int)
    ahead = lab[rows[:, None], ahead_cols].astype(np.float32)
    ahead_coverage = (np.linalg.norm(ahead - floor, axis=2) <= 23).mean(axis=1)
    return True, bool(np.mean(ahead_coverage >= 0.72) >= 0.92 and np.all(ahead_coverage >= 0.54))


def estimate_road(frame: np.ndarray) -> Road | None:
    if frame.size == 0:
        return None
    image = cv2.resize(frame, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    start = _FAR - 14
    edges = cv2.Canny(cv2.GaussianBlur(gray[start:_NEAR + 15], (3, 3), 0), 6, 19)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, 15, minLineLength=20, maxLineGap=10)
    if segments is None:
        return None

    lines = []
    detected = segments.reshape(-1, 4).tolist()
    detected.sort(key=lambda line: abs(line[3] - line[1]), reverse=True)
    for x0, y0, x1, y1 in detected[:48]:
        y0, y1 = y0 + start, y1 + start
        if abs(y1 - y0) < 20 or max(y0, y1) < _NEAR - 11:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if abs(slope) > 3:
            continue
        near = x0 + (_NEAR - y0) * slope
        if 0.0 <= near < _WIDTH:
            lines.append((near, slope, min(y0, y1)))

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    best, best_score = None, -1.0
    for left, ls, ly in lines:
        for right, rs, ry in lines:
            near_width = right - left
            if not 55 <= near_width <= 285 or min(_WIDTH / 2 - left, right - _WIDTH / 2) < near_width * 0.20:
                continue
            far_y = max(_FAR, ly - 4, ry - 4)
            if far_y > 129:
                continue
            far_left, far_right = left + (far_y - _NEAR) * ls, right + (far_y - _NEAR) * rs
            far_width = far_right - far_left
            if not 0 <= far_left < far_right < _WIDTH or not 30 <= far_width <= 0.90 * near_width:
                continue
            near_center = (left + right) / 2
            score = far_width - 0.45 * abs(near_center - _WIDTH / 2) - (far_y - _FAR)
            if score <= best_score:
                continue
            surface_ok, forward_surface = _check_surface(lab, (far_left, left), (far_right, right), far_y)
            if surface_ok:
                best = Road(far_left / _WIDTH, far_right / _WIDTH, near_center / _WIDTH, forward_surface)
                best_score = score
    return best


def ground_view_changed(before: np.ndarray, after: np.ndarray) -> bool:
    """Stop repeating a forward pulse if the central ground view stays still."""
    def ground(frame: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(resized[_FAR:_NEAR, 96:224], cv2.COLOR_BGR2GRAY)

    return bool(np.mean(cv2.absdiff(ground(before), ground(after)) > 7) >= 0.035)
