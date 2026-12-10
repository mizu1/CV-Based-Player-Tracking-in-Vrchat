"""Bounded RGB-depth reconstruction with labelled player observations."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .nameplate import Nameplate
from .filters import estimate_camera_yaw
from .navigation import BiSeNet
from .ocr_engine import TextBox, _prepare_cuda_environment, cuda_ready
from .person_tracking import PersonTracks, observe_people
from .recording import FollowRecording, RecordedFrame
from .semantic import CLASS_NAMES, PERSON, SKY, UNKNOWN, clear_screen_overlay, scene_ply
from .world_log import WorldLog

ROOT = Path(__file__).resolve().parents[1]


class DepthModel:
    def __init__(self, path: Path, prefer_cuda: bool) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        providers = ["CPUExecutionProvider"]
        if prefer_cuda and cuda_ready():
            _prepare_cuda_environment()
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        rgb = self.session.get_inputs()[0]
        self.height, self.width = (int(v) for v in rgb.shape[-2:])
        self.input_name = rgb.name
        self.provider = self.session.get_providers()[0]
        self.predict(np.zeros((self.height, self.width, 3), dtype=np.uint8))

    def predict(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        return self.session.run(["depth"], {self.input_name: batch})[0][0]


def intrinsics(width: int, height: int, fov: float, aspect: float | None = None) -> np.ndarray:
    focal = width / (2 * math.tan(math.radians(float(np.clip(fov, 35.0, 150.0))) / 2))
    vertical = focal if aspect is None else focal * height * aspect / width
    return np.array([[focal, 0.0, width / 2], [0.0, vertical, height / 2], [0.0, 0.0, 1.0]])


def unproject(points: np.ndarray, depth: np.ndarray, camera: np.ndarray) -> np.ndarray:
    x = (points[:, 0] - camera[0, 2]) / camera[0, 0]
    y = (points[:, 1] - camera[1, 2]) / camera[1, 1]
    return np.column_stack((x * depth, y * depth, depth))


def useful_depth(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth >= 0.3) & (depth <= 18.0)


def relative_pose(world: np.ndarray, pixels: np.ndarray, camera: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Return current camera -> reference camera only for supported feature matches."""
    if len(world) < 18 or np.any(np.ptp(pixels, axis=0) < (55, 32)):
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        np.ascontiguousarray(world, dtype=np.float32), np.ascontiguousarray(pixels, dtype=np.float32),
        camera, None, iterationsCount=120, reprojectionError=3.2, confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < max(14, math.ceil(len(world) * 0.45)):
        return None
    if np.linalg.norm(rvec) > math.radians(65) or np.linalg.norm(tvec) > 2.8:
        return None
    rotation = cv2.Rodrigues(rvec)[0]
    result = np.eye(4)
    result[:3, :3] = rotation.T
    result[:3, 3] = -(rotation.T @ tvec).ravel()
    return result, len(inliers)


@dataclass(frozen=True)
class NamedBox:
    name: str
    rect: tuple[float, float, float, float]
    verified: bool = False
    fresh: bool = False


@dataclass(frozen=True)
class TrackedTarget:
    id: int
    rect: tuple[float, float, float, float]
    distance: float
    observed_at: float
    generation: int


@dataclass
class View:
    points: np.ndarray
    descriptors: np.ndarray | None
    depth: np.ndarray
    intrinsics: np.ndarray
    pose: np.ndarray


class Reconstruction:
    def __init__(self, voxel_size: float = 0.18, max_voxels: int = 16000) -> None:
        self.voxel_size = voxel_size
        self.max_voxels = max_voxels
        self.voxels = OrderedDict()
        self.voxel_classes: dict[tuple[int, int, int], tuple[int, int]] = {}
        self.revision = 0
        self._semantic_snapshot: tuple[int, np.ndarray] | None = None
        self.references: deque[View] = deque(maxlen=16)
        self.anchor: View | None = None
        self.players: dict[str, dict] = {}
        self.camera_people: list[dict] = []
        self.pose: np.ndarray | None = None
        self.aligned = 0
        self.rejected = 0
        self.latest_aligned = False
        self.last_seen = 0.0
        self.inliers = 0
        self.person_tracks = PersonTracks()
        self.track_observed_at = 0.
        self._track_frame: np.ndarray | None = None
        self._track_pose: np.ndarray | None = None
        self.detector = cv2.SIFT_create(nfeatures=550, contrastThreshold=0.018)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def _match(self, current: View, reference: View) -> tuple[np.ndarray, int] | None:
        if current.descriptors is None or reference.descriptors is None:
            return None
        pairs = self.matcher.knnMatch(reference.descriptors, current.descriptors, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.77 * pair[1].distance]
        previous = reference.points[[match.queryIdx for match in matches]]
        if not len(previous):
            return None
        xs, ys = np.rint(previous).astype(int).T
        distances = reference.depth[ys, xs]
        keep = useful_depth(distances)
        pixels = current.points[[match.trainIdx for match in matches]][keep]
        points = unproject(previous[keep], distances[keep], reference.intrinsics)
        alignment = relative_pose(points, pixels, current.intrinsics)
        if alignment is None:
            return None
        transform, inliers = alignment
        return reference.pose @ transform, inliers

    def _people(self, depth: np.ndarray, people: np.ndarray, boxes: list[NamedBox], camera: np.ndarray) -> list[dict]:
        height, width = depth.shape
        observations = []
        for box in boxes:
            x, y, w, h = box.rect
            center = x + w / 2
            half = max(0.05, 0.65 * w)
            left = max(0, int((center - half) * width))
            right = min(width, int((center + half) * width))
            top = max(0, int((y + h + 0.012) * height))
            bottom = min(height, int((y + h + min(0.54, max(0.22, 7.0 * h))) * height))
            if right <= left or bottom <= top:
                continue
            cropped = people[top:bottom, left:right].astype(np.uint8)
            count, labels, stats, centers = cv2.connectedComponentsWithStats(cropped, connectivity=8)
            if count <= 1:
                continue
            valid = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 16]
            if not valid:
                continue
            index = min(valid, key=lambda i: abs(centers[i, 0] + left - center * width) + 0.4 * centers[i, 1])
            crop_depth = depth[top:bottom, left:right]
            ys, xs = np.nonzero((labels == index) & useful_depth(crop_depth))
            if len(xs) < 12:
                continue
            z = float(np.median(crop_depth[ys, xs]))
            point = np.array([[float(np.median(xs) + left), float(np.median(ys) + top)]])
            xyz = unproject(point, np.array([z]), camera)[0]
            observations.append({"name": box.name, "camera_xyz": xyz.tolist()})
        return observations

    def _track_people(self, frame: np.ndarray, depth: np.ndarray, people: np.ndarray, camera: np.ndarray,
                      boxes: list[NamedBox], at: float, pose: np.ndarray | None, fov: float) -> None:
        labels = [(box.name, box.rect, box.verified) for box in boxes if box.verified or box.fresh]
        bodies = observe_people(frame, depth, people, camera, labels)
        if pose is not None:
            for body in bodies:
                body.world_xyz = pose[:3, :3] @ body.camera_xyz + pose[:3, 3]
        yaw = 0.
        if at - self.track_observed_at <= .9:
            if pose is not None and self._track_pose is not None:
                rotation = self._track_pose[:3, :3].T @ pose[:3, :3]
                yaw = math.degrees(math.atan2(rotation[0, 2], rotation[2, 2]))
            elif self._track_frame is not None and bodies and self.person_tracks.tracks:
                yaw = estimate_camera_yaw(self._track_frame, frame, fov) or 0.
        self.person_tracks.update(bodies, at, yaw=yaw, fov=fov)
        self._track_frame, self._track_pose = frame, pose
        self.track_observed_at = at

    def update(self, frame: np.ndarray, depth: np.ndarray, person_score: np.ndarray, boxes: list[NamedBox],
               fov: float, at: float, aspect: float | None = None, *, track_people: bool = False,
               integrate: bool = True, semantics: np.ndarray | None = None) -> None:
        height, width = depth.shape
        camera = intrinsics(width, height, fov, aspect)
        people = cv2.resize(person_score, (width, height), interpolation=cv2.INTER_LINEAR) >= 0.46
        self.camera_people = self._people(depth, people, boxes, camera)
        self.last_seen = at
        excluded = cv2.dilate(people.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for box in boxes:
            x, y, w, h = box.rect
            x0, y0 = max(0, int((x - 0.026) * width)), max(0, int((y - h) * height))
            x1, y1 = min(width, int((x + w + 0.026) * width)), min(height, int((y + h + 0.018) * height))
            excluded[y0:y1, x0:x1] = True
        excluded[:int(0.23 * height), :int(0.16 * width)] = True
        excluded[:int(0.34 * height), int(0.77 * width):] = True
        excluded[int(0.94 * height):, :] = True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        keypoints, descriptors = self.detector.detectAndCompute(gray, np.uint8(~excluded) * 255)
        points = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
        xs, ys = np.rint(points).astype(int).T
        valid = useful_depth(depth[ys, xs])
        points = points[valid]
        if descriptors is not None:
            descriptors = descriptors[valid]
        view = View(points, descriptors, depth, camera, np.eye(4))
        if len(points) < 18 or np.any(np.ptp(points, axis=0) < (55, 32)):
            self.latest_aligned = False
            self.inliers = 0
            self.rejected += 1
            if track_people:
                self._track_people(frame, depth, people, camera, boxes, at, None, fov)
            return
        if self.references:
            for reference in (*reversed(self.references), self.anchor):
                if reference is None:
                    continue
                matched = self._match(view, reference)
                if matched is not None:
                    view.pose, self.inliers = matched
                    break
            else:
                self.latest_aligned = False
                self.inliers = 0
                self.rejected += 1
                if track_people:
                    self._track_people(frame, depth, people, camera, boxes, at, None, fov)
                return
        self.pose = view.pose
        self.latest_aligned = True
        self.aligned += 1
        if not self.references:
            self.references.append(view)
            self.anchor = view
        else:
            last_pose = self.references[-1].pose
            translation = np.linalg.norm(view.pose[:3, 3] - last_pose[:3, 3])
            cos_turn = (np.trace(last_pose[:3, :3].T @ view.pose[:3, :3]) - 1.0) / 2.0
            if translation >= 0.20 or cos_turn <= math.cos(math.radians(7)):
                self.references.append(view)

        if track_people:
            self._track_people(frame, depth, people, camera, boxes, at, view.pose, fov)
        if not integrate:
            return

        # Keep the mapped geometry bounded; never merge a view that failed pose registration.
        ys, xs = np.mgrid[3:height:8, 3:width:8].reshape(2, -1)
        ds = depth[ys, xs]
        good = useful_depth(ds) & ~excluded[ys, xs]
        labels = semantics[ys, xs] if semantics is not None else np.zeros_like(xs)
        good &= (labels != SKY) & (labels != PERSON)
        if np.any(good):
            xyz = unproject(np.column_stack((xs[good], ys[good])), ds[good], camera)
            xyz = xyz @ view.pose[:3, :3].T + view.pose[:3, 3]
            rgb = frame[ys[good], xs[good], ::-1]
            keys = np.floor(xyz / self.voxel_size).astype(int)
            classified = set()
            for key, point, color, label in zip(keys.tolist(), xyz.tolist(), rgb.tolist(), labels[good].tolist()):
                voxel = tuple(key)
                self.voxels[voxel] = [*point, *color]
                self.voxels.move_to_end(voxel)
                if label != UNKNOWN and voxel not in classified:
                    selected, count = self.voxel_classes.get(voxel, (label, 0))
                    if label == selected:
                        self.voxel_classes[voxel] = (selected, min(3, count + 1))
                    else:
                        self.voxel_classes[voxel] = (selected, count - 1) if count > 1 else (label, 1)
                    classified.add(voxel)
            while len(self.voxels) > self.max_voxels:
                key, _ = self.voxels.popitem(last=False)
                self.voxel_classes.pop(key, None)
            self.revision += 1
        for person in self.camera_people:
            xyz = np.asarray(person["camera_xyz"]) @ view.pose[:3, :3].T + view.pose[:3, 3]
            name = person["name"]
            self.players[name.casefold()] = {"name": name, "xyz": np.round(xyz, 3).tolist(), "seen_at": round(at, 3)}
        self.players = {name: p for name, p in self.players.items() if at - p["seen_at"] <= 60}

    def semantic_snapshot(self) -> np.ndarray:
        if self._semantic_snapshot is None or self._semantic_snapshot[0] != self.revision:
            points = [[*value[:3], self.voxel_classes.get(key, (UNKNOWN, 0))[0]]
                      for key, value in self.voxels.items()]
            self._semantic_snapshot = self.revision, np.asarray(points, dtype=np.float32).reshape(-1, 4)
        return self._semantic_snapshot[1]


class SceneMapper:
    """Sample in a single background worker so OCR and OSC keep their own timing."""

    def __init__(self, config: dict | None = None, segmenter: BiSeNet | None = None, *, prefer_cuda: bool = True) -> None:
        cfg = config or {}
        self.segmenter = segmenter
        self.model = None
        self.error = ""
        self.interval = max(0.35, float(cfg.get("interval_s", 0.75)))
        self.tracking_interval = max(.16, float(cfg.get("tracking_interval_s", .22)))
        self._lock = threading.Lock()
        self._running = False
        self._next = 0.0
        self._next_map = 0.0
        self._generation = 0
        self._world_epoch = 0
        self._recording: FollowRecording | None = None
        self.world_log: WorldLog | None = None
        self.scene = Reconstruction()
        if cfg.get("enabled", False):
            path = Path(str(cfg.get("model", "assets/depth-anything-v2-indoor-small.onnx")))
            log_dir = cfg.get("vrchat_log_dir")
            self.world_log = WorldLog(Path(log_dir).expanduser() if log_dir else None)
            try:
                if segmenter is None or "person" not in segmenter.outputs:
                    raise ValueError("BiSeNet 模型缺少人物分割输出")
                self.model = DepthModel(path if path.is_absolute() else ROOT / path, prefer_cuda)
            except Exception as exc:
                self.error = f"3D 地图不可用：{exc}"
                print(f"[mapping] {self.error}", flush=True)

    def _refresh_world(self) -> bool:
        if self.world_log is None:
            return True
        world = self.world_log.refresh()
        if world.epoch != self._world_epoch:
            self._clear_scene()
            self._world_epoch = world.epoch
        return world.state == "active"

    def capture_epoch(self) -> int | None:
        """Record the map generation before taking a screenshot."""
        with self._lock:
            if self.model is not None and self._refresh_world():
                return self._generation
            return None

    def set_recording(self, recording: FollowRecording | None) -> None:
        with self._lock:
            self._recording = recording

    def _record_world(self) -> dict | None:
        world = self.world_log.current if self.world_log is not None else None
        return {"id": world.id, "name": world.name, "state": world.state} if world is not None else None

    def _record_snapshot(self, sample: RecordedFrame, at: float, semantics: np.ndarray | None,
                         depths: np.ndarray) -> dict:
        scene = self.scene
        pose = scene.pose if scene.latest_aligned else None
        matches_frame = scene.track_observed_at == at
        tracks = []
        for track in scene.person_tracks.tracks.values():
            details = track.to_dict()
            details.pop("history", None)
            details["target"] = bool(track.name and track.name == sample.model["target_name"])
            details["visible"] = details["visible"] and matches_frame and track.seen_at == at
            details["ambiguous"] = details["ambiguous"] and matches_frame
            details["world_seen_at"] = round(track.world_at, 3) if track.world_at else None
            tracks.append(details)
        targets = [track for track in tracks if track["target"]]
        visible = sum(track["visible"] for track in targets)
        if not matches_frame:
            target_state = "not_sampled"
        elif visible > 1 or any(track["ambiguous"] for track in targets):
            target_state = "identity_uncertain"
        elif visible == 1:
            target_state = "target_visible"
        else:
            target_state = "target_missing" if targets else "not_bound"
        model = {**sample.model, "state": "aligned" if pose is not None else "pose_unaligned", "map_generation": self._generation,
                 "camera_to_map": np.round(pose, 4).tolist() if pose is not None else None,
                 "pose_inliers": scene.inliers, "tracks": tracks, "voxels": len(scene.voxels), "target_state": target_state,
                 "semantic_mask": semantics, "camera_depth": depths,
                 "world_points": scene.semantic_snapshot(), "map_revision": scene.revision}
        if pose is not None:
            step = max(1, len(scene.voxels) // 180)
            model["cloud"] = [value[:3] for value in islice(scene.voxels.values(), 0, None, step)][:180]
        return model

    def submit(self, frame: np.ndarray, plates: list[Nameplate], fov: float, *, epoch: int | None,
               keyframe: bool = False, track_people: bool = False, target_name: str = "",
               verify_name: Callable[[str], bool] | None = None, verified_ids: set[int] | None = None,
               captured_at: float | None = None, ocr_candidates: list[TextBox] | None = None) -> None:
        recorder = self._recording
        if epoch is None and recorder is None:
            return
        at = captured_at or time.time()
        now = time.monotonic()
        reason = None
        integrate = False
        with self._lock:
            if epoch is None:
                reason = "model_unavailable"
            elif not self._refresh_world() or epoch != self._generation:
                reason = "world_changed"
            elif self._running or (not keyframe and now < self._next):
                reason = "model_busy" if self._running else "between_observations"
            else:
                self._running = True
                self._next = now + (self.tracking_interval if track_people else self.interval)
                integrate = keyframe or now >= self._next_map
                if integrate:
                    self._next_map = now + self.interval
        sample = None
        if recorder is not None:
            try:
                sample = recorder.capture(frame, at, mapped=reason is None)
                if sample is not None:
                    height, width = frame.shape[:2]
                    sample.model = {
                        "world": self._record_world(), "target_name": recorder.target or target_name or None,
                        "map_generation": epoch,
                        "ocr": [{"text": b.text, "score": round(float(b.score), 3),
                                 "rect": [round(v / axis, 4) for v, axis in zip(b.rect, (width, height, width, height))]}
                                for b in (ocr_candidates or [])[:24] if b.text],
                        "nameplates": [{"id": p.track_id, "text": p.text, "score": round(float(p.score), 3),
                                        "rect": [round(v / axis, 4) for v, axis in zip(p.rect, (width, height, width, height))]}
                                       for p in plates if p.text],
                    }
            except Exception as exc:
                recorder.error = f"Recording capture: {exc}"
                if sample is not None:
                    sample.finish({"state": "recording_error", "error": recorder.error})
                sample = None
        if reason is not None:
            if sample is not None:
                sample.finish({**sample.model, "state": reason})
            return
        try:
            height, width = frame.shape[:2]
            boxes = []
            for plate in plates:
                if not plate.text or plate.score < .65:
                    continue
                confirmed = bool(target_name and verify_name and verify_name(plate.text)
                                 and verified_ids and plate.track_id in verified_ids)
                rect = tuple(value / axis for value, axis in zip(plate.rect, (width, height, width, height)))
                boxes.append(NamedBox(target_name if confirmed else plate.text, rect, confirmed,
                                      bool(verified_ids and plate.track_id in verified_ids)))
            sample_frame = cv2.resize(frame, (self.model.width, self.model.height), interpolation=cv2.INTER_AREA)
            args = (sample_frame, boxes, fov, width / height, at, epoch, track_people, integrate, sample)
            threading.Thread(target=self._observe, args=args, daemon=True).start()
        except Exception as exc:
            with self._lock:
                self._running = False
                if epoch == self._generation:
                    self.error = f"3D 画面采样失败：{exc}"
                if sample is not None:
                    sample.finish({**sample.model, "state": "model_error", "error": str(exc)})

    def _observe(self, frame: np.ndarray, boxes: list[NamedBox], fov: float, aspect: float, at: float, generation: int,
                 track_people: bool = False, integrate: bool = True, recording_frame: RecordedFrame | None = None) -> None:
        try:
            depths = self.model.predict(frame)
            if hasattr(self.segmenter, "predict_scene"):
                persons, labels = self.segmenter.predict_scene(frame)
                semantics = cv2.resize(labels, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                clear_screen_overlay(semantics)
            else:
                persons = self.segmenter.predict_person(frame)
                semantics = None
            with self._lock:
                if self._refresh_world() and generation == self._generation:
                    self.scene.update(frame, depths, persons, boxes, fov, at, aspect,
                                      track_people=track_people, integrate=integrate, semantics=semantics)
                    self.error = ""
                    if recording_frame is not None:
                        recording_frame.finish(self._record_snapshot(recording_frame, at, semantics, depths))
                elif recording_frame is not None:
                    recording_frame.finish({**recording_frame.model, "state": "world_changed"})
        except Exception as exc:
            with self._lock:
                if generation == self._generation:
                    self.error = f"3D 地图观测失败：{exc}"
                    self.scene.latest_aligned = False
                if recording_frame is not None:
                    recording_frame.finish({**recording_frame.model, "state": "model_error", "error": str(exc)})
        finally:
            with self._lock:
                self._running = False

    def reset(self) -> None:
        with self._lock:
            self._clear_scene()

    def _clear_scene(self) -> None:
        self.scene = Reconstruction()
        self._generation += 1
        self._next = 0.0
        self._next_map = 0.0

    def tracked_target(self, name: str, *, after: float = 0.) -> tuple[float, TrackedTarget | None]:
        with self._lock:
            if not self._refresh_world():
                return 0., None
            at = self.scene.track_observed_at
            if at < after or time.time() - at > .65:
                return at, None
            tracks = [track for track in self.scene.person_tracks.tracks.values()
                      if track.name == name and track.visible and track.hits >= 2]
            if len(tracks) != 1:
                return at, None
            track = tracks[0]
            x, _, z = track.observation.camera_xyz
            return at, TrackedTarget(track.id, track.observation.rect, math.hypot(x, z), at, self._generation)

    def tracked_bearing(self, name: str, *, after: float = 0.) -> float | None:
        with self._lock:
            if not self._refresh_world():
                return None
            scene = self.scene
            at = scene.last_seen
            if not scene.latest_aligned or scene.pose is None or at < after or time.time() - at > .8:
                return None
            tracks = [t for t in scene.person_tracks.tracks.values()
                      if t.name == name and t.world_xyz is not None and 0 <= at - t.world_at <= 1.4]
            if len(tracks) != 1:
                return None
            track = tracks[0]
            predicted = track.world_xyz + min(.45, at - track.world_at) * track.world_velocity
            relative = (predicted - scene.pose[:3, 3]) @ scene.pose[:3, :3]
            if np.linalg.norm(relative[[0, 2]]) < .35:
                return None
            return math.degrees(math.atan2(relative[0], relative[2]))

    def bearing(self, name: str, *, after: float = 0.0) -> float | None:
        """Give a nearby search hint using a fresh aligned camera and last seen player."""
        now = time.time()
        with self._lock:
            if not self._refresh_world():
                return None
            scene = self.scene
            person = scene.players.get(name.casefold())
            if (person is None or not scene.latest_aligned or scene.pose is None
                    or scene.last_seen < after or now - scene.last_seen > 1.25 or now - person["seen_at"] > 12):
                return None
            relative = (np.asarray(person["xyz"]) - scene.pose[:3, 3]) @ scene.pose[:3, :3]
            if np.linalg.norm(relative[[0, 2]]) < 0.35:
                return None
            return math.degrees(math.atan2(relative[0], relative[2]))

    def player_distance(self, matches_name: Callable[[str], bool], bearing: float, *, after: float = 0.0) -> float | None:
        """Use a fresh camera-relative person estimate, even between aligned map views."""
        with self._lock:
            if not self._refresh_world() or self.scene.last_seen < after or time.time() - self.scene.last_seen > 1.2:
                return None
            distances = []
            for person in self.scene.camera_people:
                if not matches_name(person["name"]):
                    continue
                x, _, z = person["camera_xyz"]
                if z > 0 and abs(math.degrees(math.atan2(x, z)) - bearing) <= 12.0:
                    distances.append(math.hypot(x, z))
            return distances[0] if len(distances) == 1 else None

    def status(self, points: int = 0) -> dict:
        with self._lock:
            self._refresh_world()
            world = self.world_log.current if self.world_log is not None else None
            scene = self.scene
            detail = {"ready": self.model is not None, "provider": self.model.provider if self.model is not None else None,
                      "world": {"state": world.state, "id": world.id, "name": world.name} if world else {"state": "disabled"},
                      "map_generation": self._generation,
                      "error": self.error or None, "aligned_views": scene.aligned, "rejected_views": scene.rejected,
                      "latest_aligned": scene.latest_aligned, "inliers": scene.inliers, "voxels": len(scene.voxels),
                      "observed_at": round(scene.last_seen, 3) if scene.last_seen else None,
                      "tracking_interval_s": self.tracking_interval,
                      "track_observed_at": round(scene.track_observed_at, 3) if scene.track_observed_at else None}
            detail["semantic_classes"] = list(CLASS_NAMES)
            detail["semantic_model"] = (isinstance(self.segmenter, BiSeNet)
                                        and {"semantic_id", "semantic_score"} <= self.segmenter.outputs)
            if points:
                count = min(max(1, points), 16000)
                stride = max(1, math.ceil(len(scene.voxels) / count))
                samples = list(islice(scene.voxels.items(), 0, None, stride))
                detail.update({"coordinates": "first-camera frame, x right, y down, z forward, estimated metres",
                               "camera_to_map": np.round(scene.pose, 4).tolist() if scene.pose is not None else None,
                               "points_xyz_rgb": [[round(x, 3), round(y, 3), round(z, 3), r, g, b]
                                                  for _, (x, y, z, r, g, b) in samples],
                               "point_classes": [scene.voxel_classes.get(key, (UNKNOWN, 0))[0] for key, _ in samples],
                               "people": [p for p in scene.players.values() if time.time() - p["seen_at"] <= 60],
                               "tracks": [track.to_dict() for track in scene.person_tracks.tracks.values()
                                          if time.time() - track.seen_at <= 3.],
                               "latest_camera_people": scene.camera_people})
            return detail

    def export_ply(self, *, semantic: bool = False) -> str | None:
        if semantic:
            with self._lock:
                self._refresh_world()
                world = self.scene.semantic_snapshot()
            return scene_ply(world) if len(world) else None
        snapshot = self.status(points=16000)
        points = snapshot["points_xyz_rgb"]
        if not points:
            return None
        # The yellow cross marks the last observed body position in the map.
        for person in snapshot["people"]:
            center = np.asarray(person["xyz"])
            for axis in np.eye(3):
                for offset in np.linspace(-0.20, 0.20, 11):
                    point = np.round(center + offset * axis, 3).tolist()
                    points.append([*point, 255, 221, 45])
        header = ["ply", "format ascii 1.0", "comment Camera-local map in estimated metres; y points down",
                  f"element vertex {len(points)}", "property float x", "property float y", "property float z",
                  "property uchar red", "property uchar green", "property uchar blue", "end_header"]
        return "\n".join([*header, *(" ".join(map(str, point)) for point in points)]) + "\n"
