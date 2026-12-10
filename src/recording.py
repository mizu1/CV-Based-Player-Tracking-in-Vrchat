"""Low-rate, frame-matched video and telemetry for follow diagnostics."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .model_replay import MODEL_PANELS, ModelReplay, render_model


@dataclass
class RecordedFrame:
    image: np.ndarray
    captured_at: float
    elapsed: float
    phase: str
    ready: threading.Event = field(default_factory=threading.Event)
    model: dict = field(default_factory=dict)

    def finish(self, model: dict) -> None:
        self.model = model
        self.ready.set()


class FollowRecording:
    def __init__(self, directory: Path, options: dict, phase: Callable[[], str | None]) -> None:
        self.directory = directory
        self.phase = phase
        self.target = ""
        self.fps = min(8., max(1., float(options.get("fps", 4))))
        self.size = (448, 252)
        self.max_seconds = max(1., float(options.get("max_seconds", 600)))
        self._started = time.monotonic()
        self._next = self._started
        self._sampled = False
        self._queue: queue.Queue[RecordedFrame] = queue.Queue(maxsize=12)
        self._lifecycle = threading.Lock()
        self._closing = threading.Event()
        self._closed = threading.Event()
        self._summary: dict = {}
        self.video: Path | None = None
        self.model_video: Path | None = None
        self.replay: ModelReplay | None = None
        self.error: str | None = None
        self.frames = 0
        self.dropped = 0
        self.capped = False
        self._worker = threading.Thread(target=self._write, name="follow-recording", daemon=True)
        self._worker.start()

    def capture(self, frame: np.ndarray, at: float, *, mapped: bool = True) -> RecordedFrame | None:
        with self._lifecycle:
            now = time.monotonic()
            if self._closing.is_set() or self.error is not None:
                return None
            if now - self._started > self.max_seconds:
                self.capped = True
                return None
            # Give frames with synchronized model results priority over raw views.
            margin = -.03 if mapped else .13
            if self._sampled and now < self._next + margin:
                return None
            self._next = max(self._next + 1. / self.fps, now)
            self._sampled = True
            image = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            sample = RecordedFrame(image, at, now - self._started, self.phase() or "starting")
            try:
                self._queue.put_nowait(sample)
            except queue.Full:
                self.dropped += 1
                return None
            return sample

    def finish(self, summary: dict) -> None:
        with self._lifecycle:
            if not self._closing.is_set():
                self._summary = dict(summary)
                self._closing.set()
        self._worker.join(timeout=1.)

    def status(self) -> dict:
        complete = self._closed.is_set()
        world = self.directory / "world.ply"
        return {"directory": str(self.directory), "video": str(self.video) if self.video else None,
                "timeline": str(self.directory / "timeline.jsonl") if self.frames else None,
                "model_video": str(self.model_video) if self.model_video else None,
                "model_archive": str(self.directory / "model.zip") if complete and self.replay is not None else None,
                "world_ply": str(world) if complete and world.is_file() else None,
                "frames": self.frames, "dropped": self.dropped, "capped": self.capped,
                "fps": self.fps, "size": list(self.size), "ready": complete and self.video is not None,
                "error": self.error}

    def _open_video(self, name: str, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
        for extension, codec in (("mp4", "mp4v"), ("avi", "MJPG")):
            path = self.directory / f"{name}.{extension}"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if writer.isOpened():
                return writer, path
            writer.release()
        raise RuntimeError("No available OpenCV video encoder")

    def _write(self) -> None:
        writer = model_writer = timeline = None
        last_world = {}
        try:
            while not self._closing.is_set() or not self._queue.empty():
                try:
                    sample = self._queue.get(timeout=.1)
                except queue.Empty:
                    continue
                if writer is None:
                    self.directory.mkdir(parents=True, exist_ok=False)
                    writer, self.video = self._open_video("view", self.size)
                    model_writer, self.model_video = self._open_video("model", (self.size[0] * MODEL_PANELS, self.size[1]))
                    self.replay = ModelReplay(self.directory)
                    timeline = (self.directory / "timeline.jsonl").open("w", encoding="utf-8")
                model = sample.model if sample.ready.wait(.7) else {**sample.model, "state": "model_timeout"}
                if model.get("world_points") is not None:
                    last_world = {key: model[key] for key in ("world_points", "map_generation", "map_revision")}
                elif (last_world and model.get("map_generation") == last_world["map_generation"]
                      and model.get("state") in ("model_busy", "between_observations", "model_timeout")):
                    model = {**model, **last_world, "world_held": True}
                files = self.replay.write(self.frames, model)
                writer.write(draw_frame(sample, model))
                model_writer.write(render_model(sample.image, model, sample.elapsed))
                row = {"frame": self.frames, "captured_at": round(sample.captured_at, 3),
                       "elapsed_s": round(sample.elapsed, 3), "phase": sample.phase, **files,
                       **{key: value for key, value in model.items()
                          if key not in ("cloud", "semantic_mask", "camera_depth", "world_points")}}
                timeline.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                timeline.flush()
                self.frames += 1
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if writer is not None:
                writer.release()
            if model_writer is not None:
                model_writer.release()
            if self.replay is not None:
                try:
                    self.replay.close()
                except Exception as exc:
                    self.error = f"Model archive: {exc}"
            if timeline is not None:
                timeline.close()
            if self.directory.is_dir():
                try:
                    details = {"fps": self.fps, "size": list(self.size), "frames": self.frames,
                               "dropped": self.dropped, "capped": self.capped, "error": self.error,
                               "task": self._summary}
                    (self.directory / "summary.json").write_text(json.dumps(details, ensure_ascii=False, indent=2),
                                                                encoding="utf-8")
                except OSError as exc:
                    self.error = str(exc)
            self._closed.set()


def draw_frame(sample: RecordedFrame, model: dict) -> np.ndarray:
    image = sample.image.copy()
    height, width = image.shape[:2]
    cv2.rectangle(image, (0, 0), (width, 22), (14, 19, 25), -1)
    label = f"{sample.elapsed:06.1f}s {sample.phase.upper()} {model.get('state', 'unmapped').upper()}"
    if model.get("target_state"):
        label += " | " + model["target_state"].upper()
    cv2.putText(image, label, (7, 15), cv2.FONT_HERSHEY_SIMPLEX, .38, (230, 240, 245), 1, cv2.LINE_AA)
    for plate in model.get("nameplates", []):
        x, y, w, h = plate["rect"]
        cv2.rectangle(image, (int(x * width), int(y * height)), (int((x + w) * width), int((y + h) * height)),
                      (171, 207, 130), 1)
    for track in model.get("tracks", []):
        if not track["visible"]:
            continue
        x, y, w, h = track["rect"]
        x0, y0 = int(x * width), int(y * height)
        x1, y1 = int((x + w) * width), int((y + h) * height)
        color = (44, 218, 255) if track["target"] else (250, 216, 88)
        distance = math.hypot(track["camera_xyz"][0], track["camera_xyz"][2])
        tag = f"{'TARGET ' if track['target'] else ''}#{track['id']} {distance:.1f}m"
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 1)
        cv2.putText(image, tag, (x0, max(35, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .37, color, 1, cv2.LINE_AA)
    if model.get("camera_to_map"):
        _draw_overhead(image, model)
    return image


def _draw_overhead(image: np.ndarray, model: dict) -> None:
    height, width = image.shape[:2]
    left, top, right, bottom = width - 111, height - 107, width - 6, height - 6
    pose = model["camera_to_map"]
    cx, cz = pose[0][3], pose[2][3]
    center = ((left + right) // 2, (top + bottom) // 2)

    def project(point: list[float]) -> tuple[int, int]:
        return (int(center[0] + 6 * (point[0] - cx)), int(center[1] - 6 * (point[2] - cz)))

    cv2.rectangle(image, (left, top), (right, bottom), (20, 28, 34), -1)
    for point in model.get("cloud", []):
        x, y = project(point)
        if left < x < right and top + 12 < y < bottom:
            cv2.circle(image, (x, y), 1, (107, 112, 116), -1)
    for track in model.get("tracks", []):
        if track["xyz"] is None:
            continue
        x, y = project(track["xyz"])
        if left < x < right and top + 12 < y < bottom:
            color = (44, 218, 255) if track["target"] else (250, 216, 88)
            cv2.circle(image, (x, y), 3, color, -1 if track["visible"] else 1)
    tip = (int(center[0] + 10 * pose[0][2]), int(center[1] - 10 * pose[2][2]))
    cv2.arrowedLine(image, center, tip, (110, 248, 158), 1, tipLength=.33)
    cv2.circle(image, center, 2, (110, 248, 158), -1)
    cv2.putText(image, "MAP XZ", (left + 5, top + 11), cv2.FONT_HERSHEY_SIMPLEX, .32, (205, 217, 222), 1, cv2.LINE_AA)
