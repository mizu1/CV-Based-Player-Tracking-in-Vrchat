"""截屏 → 检测 → 几何筛选 → 识别 → 名字框，一条可复用的实时管线。"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .capture import ScreenCapture
from .nameplate import Nameplate, NameplateLocator, rect_iou
from .ocr_engine import OCREngine, TextBox

if TYPE_CHECKING:
    from .mapping import SceneMapper

__all__ = ["LiveLocator", "scale_boxes"]

_DARK_NAME_LUT = np.uint8(255 * (np.arange(256) / 255.0) ** 0.62)


def scale_boxes(boxes: list[TextBox], factor: float) -> list[TextBox]:
    """把在缩放图上算出的框还原到原图坐标。"""
    if abs(factor - 1.0) < 1e-6:
        return boxes
    inv = 1.0 / factor
    return [TextBox(b.points * inv, b.text, b.score, b.tag) for b in boxes]


class LiveLocator:
    """一次 scan() = 抓一帧 + 跑完整定位流程。"""

    def __init__(
        self,
        engine: OCREngine,
        locator: NameplateLocator,
        capture: ScreenCapture,
        scale: float = 1.0,
        max_crops: int = 24,
        det_only: bool = False,
        *,
        mapper: SceneMapper | None = None,
        map_fov: float = 90.0,
    ) -> None:
        self.engine = engine
        self.locator = locator
        self.capture = capture
        self.scale = float(scale)
        self.max_crops = int(max_crops)
        self.det_only = bool(det_only)
        self.mapper = mapper if not det_only else None
        self.map_fov = map_fov
        self._map_epoch: int | None = None
        self.frames = 0
        self.last_frame: np.ndarray | None = None
        self.last_plates: list[Nameplate] = []

    def scan(self, *, allow_colored_name: Callable[[str], bool] | None = None,
             map_keyframe: bool = False, map_observation: bool = True,
             focus: tuple[float, float] | None = None, target_retry: bool = False,
             target_suffix: str | None = None, track_name: str = "") -> tuple[np.ndarray, list[Nameplate], list[TextBox]]:
        epoch = self.mapper.capture_epoch() if self.mapper is not None else None
        if epoch != self._map_epoch:
            self.locator.reset_tracking()
            self._map_epoch = epoch
            focus = None
        frame = self.capture.grab()
        captured_at = time.time()
        work = frame
        left = top = 0
        if focus is not None:
            height, width = frame.shape[:2]
            x, y = focus
            if 0 <= x < width and 0 <= y < height:
                left = max(0, int(x - width * 0.24))
                top = max(0, int(y - height * 0.25))
                right = min(width, int(x + width * 0.24))
                bottom = min(height, int(y + height * 0.25))
                work = frame[top:bottom, left:right]
        if self.scale != 1.0:
            work = cv2.resize(work, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

        self.locator.set_frame(frame)
        boxes = scale_boxes(self.engine.detect(work), self.scale)
        if left or top:
            offset = np.array([left, top], dtype=np.float32)
            boxes = [TextBox(box.points + offset, box.text, box.score, box.tag) for box in boxes]
        named_target = allow_colored_name is not None and not self.det_only
        candidates = self.locator.geometry_filter(boxes, named_target=named_target)
        if not self.det_only and candidates:
            candidates = self.engine.recognize(frame, candidates, max_crops=self.max_crops)
        if named_target and target_retry and not any(
            box.score >= self.locator.min_score and allow_colored_name(box.text) for box in candidates
        ):
            candidates.extend(self._recover_target(frame, candidates, allow_colored_name, target_suffix))
        plates = self.locator.finalize(
            candidates, frame, require_text=not self.det_only, allow_colored_name=allow_colored_name,
        )
        self.frames += 1
        self.last_frame = frame
        self.last_plates = plates
        if map_observation and self.mapper is not None:
            current_plates = set()
            if track_name and named_target:
                for plate in plates:
                    for box in candidates:
                        target_match = allow_colored_name(box.text) and allow_colored_name(plate.text)
                        same_read = box.score >= .82 and box.text.strip().casefold() == plate.text.casefold()
                        if box.score >= .65 and (target_match or same_read) and rect_iou(plate.rect, box.rect) >= .5:
                            current_plates.add(plate.track_id)
                            break
            self.mapper.submit(frame, plates, self.map_fov, epoch=epoch, keyframe=map_keyframe,
                               track_people=bool(track_name), target_name=track_name, verify_name=allow_colored_name,
                               verified_ids=current_plates, captured_at=captured_at, ocr_candidates=candidates)
        return frame, plates, candidates

    def observe_people(self) -> np.ndarray:
        """Capture a body-tracking frame without running text detection or OCR."""
        epoch = self.mapper.capture_epoch()
        frame = self.capture.grab()
        captured_at = time.time()
        self.frames += 1
        self.last_frame = frame
        self.mapper.submit(frame, [], self.map_fov, epoch=epoch, track_people=True, captured_at=captured_at)
        return frame

    def _recover_target(self, frame: np.ndarray, candidates: list[TextBox],
                        verify: Callable[[str], bool], suffix: str | None) -> list[TextBox]:
        if suffix:
            widened = []
            for box in candidates:
                if box.text.strip(" _-") != suffix:
                    continue
                x, y, w, h = box.rect
                left = max(0, x - 1.65 * h)
                widened.append(TextBox(np.float32([[left, y], [x + w, y], [x + w, y + h], [left, y + h]])))
            if widened:
                recognized = self.engine.recognize(frame, widened, max_crops=min(self.max_crops or 8, 8))
                verified = [b for b in recognized if b.score >= self.locator.min_score and verify(b.text)]
                if verified:
                    return verified

        height, width = frame.shape[:2]
        left, right = int(width * 0.265), int(width * 0.735)
        top, bottom = int(height * 0.055), int(height * 0.76)
        scale = 1.35
        work = cv2.resize(cv2.LUT(frame[top:bottom, left:right], _DARK_NAME_LUT), None,
                          fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        offset = np.float32([left, top])
        boxes = [TextBox(b.points / scale + offset) for b in self.engine.detect(work)]
        boxes = self.locator.geometry_filter(boxes, named_target=True)
        limit = min(self.max_crops or 8, 8)
        boxes.sort(key=lambda box: abs(box.center[0] - width / 2))
        boxes = [TextBox((b.points - offset) * scale) for b in boxes[:limit]]
        recognized = self.engine.recognize(work, boxes, max_crops=limit)
        return [TextBox(b.points / scale + offset, b.text, b.score, b.tag) for b in recognized
                if b.score >= self.locator.min_score and verify(b.text)]
