"""BiSeNet ground segmentation and camera-relative ground-plane navigation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .ocr_engine import _prepare_cuda_environment, cuda_ready
from .semantic import classify

ROOT = Path(__file__).resolve().parents[1]
UNKNOWN, FREE, BLOCKED = 0, 1, 2


class BiSeNet:
    """The exported ONNX model returns ground and non-ground confidence maps."""

    def __init__(self, model: Path, prefer_cuda: bool = True) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        providers = ["CPUExecutionProvider"]
        if prefer_cuda and cuda_ready():
            _prepare_cuda_environment()
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        input_info = self.session.get_inputs()[0]
        self.height, self.width = (int(v) for v in input_info.shape[-2:])
        self.input_name = input_info.name
        self.outputs = {item.name for item in self.session.get_outputs()}
        self.provider = self.session.get_providers()[0]

    def _predict(self, frame: np.ndarray, outputs: list[str]) -> list[np.ndarray]:
        image = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        return [output[0] for output in self.session.run(outputs, {self.input_name: tensor})]

    def predict(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ground, obstacle = self._predict(frame, ["ground", "obstacle"])
        return ground, obstacle

    def predict_person(self, frame: np.ndarray) -> np.ndarray | None:
        if "person" not in self.outputs:
            return None
        return self._predict(frame, ["person"])[0]

    def predict_scene(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outputs = ["ground", "obstacle", "person"]
        if {"semantic_id", "semantic_score"} <= self.outputs:
            outputs += ["semantic_id", "semantic_score"]
        ground, obstacle, person, *semantic = self._predict(frame, outputs)
        return person, classify(ground, obstacle, person, *semantic)


@dataclass(frozen=True)
class Route:
    yaw: float
    distance: float

    @property
    def advance(self) -> bool:
        return self.yaw == 0.0


@dataclass(frozen=True)
class GroundMap:
    """Camera-local ground cells in units of camera height. No world pose is assumed."""

    cells: np.ndarray
    lateral: np.ndarray
    depth: np.ndarray

    def route(self, preferred_yaw: float = 0.0, minimum_turn: float = 0.0) -> Route | None:
        # Pad around obstacles and unknown cells before checking continuous paths.
        free = cv2.erode((self.cells == FREE).astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_REPLICATE)
        _, components = cv2.connectedComponents(free, connectivity=4)
        center = int(np.argmin(abs(self.lateral)))
        start = int(components[0, center])
        if not start:
            return None

        best, best_score = None, -math.inf
        rows = np.arange(len(self.depth))
        turns = sorted({max(minimum_turn, degrees) for degrees in (15.0, 20.0, 25.0, 30.0, 35.0)})
        headings = [0.0, *(sign * degrees for degrees in turns if degrees <= 45.0 for sign in (-1, 1))]
        for yaw in headings:
            x = self.depth * math.tan(math.radians(yaw))
            cols = np.rint((x - self.lateral[0]) / (self.lateral[1] - self.lateral[0])).astype(int)
            inside = (cols >= 0) & (cols < len(self.lateral))
            allowed = inside & (components[rows, np.clip(cols, 0, len(self.lateral) - 1)] == start)
            end = np.flatnonzero(~allowed)
            length = int(end[0]) if end.size else len(rows)
            distance = float(self.depth[length - 1] - self.depth[0]) if length else 0.0
            if distance < 0.75:
                continue
            score = min(distance, 2.4) - abs(yaw - preferred_yaw) * 0.015 - abs(yaw) * 0.008
            if score > best_score:
                best, best_score = Route(yaw, distance), score
        return best

    def to_dict(self) -> dict:
        return {
            "coordinates": "camera-local ground plane, camera-height units",
            "x_start": round(float(self.lateral[0]), 3),
            "z_start": round(float(self.depth[0]), 3),
            "cell_size": round(float(self.lateral[1] - self.lateral[0]), 3),
            "legend": {"0": "unknown", "1": "visible ground", "2": "blocked view"},
            "rows": ["".join(map(str, row)) for row in self.cells.tolist()],
        }


def project_ground(ground: np.ndarray, blocked: np.ndarray, aspect: float, fov: float, horizon: float) -> GroundMap:
    """Project the visible lower image onto a flat plane with y=0 and camera height=1."""
    height, width = ground.shape
    focal = 0.5 / math.tan(math.radians(fov) / 2)
    vertical_focal = focal * aspect
    near = vertical_focal / (0.93 - horizon)
    far = min(near + 4.8, vertical_focal / (max(0.62, horizon + 0.09) - horizon))
    size = 0.15
    lateral = np.arange(-22, 23) * size
    depth = np.arange(near, far, size)
    rr, cc = np.broadcast_arrays(
        ((horizon + vertical_focal / depth[:, None]) * (height - 1)).astype(int),
        ((0.5 + focal * lateral[None, :] / depth[:, None]) * (width - 1)).astype(int),
    )
    valid = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
    cells = np.zeros(rr.shape, dtype=np.uint8)
    cells[valid] = np.where(blocked[rr[valid], cc[valid]], BLOCKED,
                            np.where(ground[rr[valid], cc[valid]], FREE, UNKNOWN))
    return GroundMap(cells, lateral, depth)


class SemanticNavigator:
    def __init__(self, cfg: dict | None = None, *, prefer_cuda: bool = True) -> None:
        settings = cfg or {}
        self.segmenter = None
        self.error = ""
        self.horizon = float(np.clip(float(settings.get("horizon_y", 0.50)), 0.30, 0.65))
        self.last: tuple[float, GroundMap, Route | None] | None = None
        if settings.get("enabled", False):
            model = Path(str(settings.get("model", "assets/bisenetv2-ade20k.onnx")))
            if not model.is_absolute():
                model = ROOT / model
            try:
                self.segmenter = BiSeNet(model, prefer_cuda)
            except Exception as exc:
                self.error = f"无法加载 BiSeNet：{exc}"
                print(f"[navigation] {self.error}", flush=True)

    @property
    def ready(self) -> bool:
        return self.segmenter is not None

    def plan(
        self, first: np.ndarray, second: np.ndarray, fov: float,
        preferred_yaw: float = 0.0, minimum_turn: float = 0.0,
    ) -> Route | None:
        if self.segmenter is None:
            return None
        try:
            ground_a, obstacle_a = self.segmenter.predict(first)
            ground_b, obstacle_b = (ground_a, obstacle_a) if first is second else self.segmenter.predict(second)
            obstacle = (obstacle_a >= 0.55) | (obstacle_b >= 0.55)
            ground = (ground_a >= 0.52) & (ground_b >= 0.52) & ~obstacle
            fov = float(np.clip(float(fov), 35, 150))
            aspect = second.shape[1] / second.shape[0]
            grid = project_ground(ground, obstacle, aspect, fov, self.horizon)
            route = grid.route(preferred_yaw, minimum_turn)
        except Exception as exc:
            self.error = f"BiSeNet 道路推理失败：{exc}"
            self.last = None
            return None
        self.error = ""
        self.last = (time.time(), grid, route)
        return route

    def status(self, *, include_map: bool = False) -> dict:
        info = {"mode": "bisenetv2" if self.ready else "edges", "provider": self.segmenter.provider if self.ready else None,
                "error": self.error or None}
        last = self.last
        if last is not None:
            observed_at, grid, route = last
            info["observed_at"] = round(observed_at, 3)
            info["route"] = {"yaw": route.yaw, "clearance": round(route.distance, 2)} if route is not None else None
            if include_map:
                info["map"] = grid.to_dict()
        return info
