"""Associate segmented people over time in camera and map coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import math

import cv2
import numpy as np


@dataclass
class PersonObservation:
    rect: tuple[float, float, float, float]
    camera_xyz: np.ndarray
    appearance: np.ndarray
    name: str = ""
    world_xyz: np.ndarray | None = None
    label: str = ""

    @property
    def center(self) -> np.ndarray:
        x, y, w, h = self.rect
        return np.array([x + w / 2, y + h / 2])


def observe_people(frame: np.ndarray, depth: np.ndarray, people: np.ndarray, camera: np.ndarray,
                   labels: list[tuple[str, tuple[float, float, float, float], bool]]) -> list[PersonObservation]:
    height, width = depth.shape
    mask = np.uint8(people)
    mask[:int(height * .23), :int(width * .16)] = 0
    mask[:int(height * .34), int(width * .77):] = 0
    mask[int(height * .96):, :] = 0
    count, regions, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = []
    for index in sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:14]:
        x, y, w, h, area = stats[index]
        if area < 16 or h < max(8, height * .035) or w < 3 or w > h * 2:
            continue
        members = regions[y:y+h, x:x+w] == index
        local_depth = depth[y:y+h, x:x+w]
        valid = members & np.isfinite(local_depth) & (local_depth >= .3) & (local_depth <= 18.)
        if valid.sum() < 12:
            continue
        rows, cols = np.nonzero(valid)
        z = float(np.median(local_depth[valid]))
        point_x, point_y = np.median(cols) + x, np.median(rows) + y
        xyz = np.array([(point_x - camera[0, 2]) / camera[0, 0] * z,
                        (point_y - camera[1, 2]) / camera[1, 1] * z, z])
        hist = cv2.calcHist([hsv[y:y+h, x:x+w]], [0, 1, 2], np.uint8(members),
                            [10, 3, 5], [0, 180, 0, 256, 0, 256]).ravel()
        hist /= max(float(hist.sum()), 1.)
        result.append(PersonObservation((x / width, y / height, w / width, h / height), xyz, hist))

    for name, (left, top, w, h), verified in sorted(labels, key=lambda label: not label[2]):
        if not verified and "/" in name:
            continue
        candidates = []
        for body in result:
            x, y, bw, bh = body.rect
            dx = abs(left + w / 2 - x - bw / 2)
            gap = y - top - h
            if dx <= max(.035, bw * .55) and -bh * .20 <= gap <= max(.075, bh * .95):
                candidates.append((dx / max(.035, bw) + abs(gap) / max(.08, bh), body))
        candidates.sort(key=lambda item: item[0])
        if candidates and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] >= .22):
            body = candidates[0][1]
            if verified:
                body.name = name
            if not body.label:
                body.label = name
    return result


@dataclass
class PersonTrack:
    id: int
    observation: PersonObservation
    seen_at: float
    name: str = ""
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    world_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    world_xyz: np.ndarray | None = None
    world_at: float = 0.
    visible: bool = True
    ambiguous: bool = False
    history: deque[tuple[float, tuple[float, float, float]]] = field(default_factory=lambda: deque(maxlen=16))
    label: str = ""
    label_hits: int = 0

    def update(self, body: PersonObservation, at: float, previous_center: np.ndarray) -> None:
        dt = max(.04, at - self.seen_at)
        self.velocity = .45 * self.velocity + .55 * np.clip((body.center - previous_center) / dt, -.6, .6)
        if body.world_xyz is not None:
            if self.world_xyz is not None and at - self.world_at <= 1.5:
                speed = (body.world_xyz - self.world_xyz) / max(.04, at - self.world_at)
                if np.linalg.norm(speed) <= 4.:
                    self.world_velocity = .5 * self.world_velocity + .5 * speed
                else:
                    self.world_velocity.fill(0.)
            self.world_xyz, self.world_at = body.world_xyz, at
            self.record_position()
        body.appearance = .7 * self.observation.appearance + .3 * body.appearance
        self.observation, self.seen_at = body, at
        self.name = body.name or self.name
        self.record_label(body.label)
        self.hits += 1
        self.visible = True
        self.ambiguous = False

    def record_position(self) -> None:
        if self.world_xyz is not None:
            self.history.append((round(self.world_at, 3), tuple(np.round(self.world_xyz, 3).tolist())))

    def record_label(self, label: str) -> None:
        if label:
            self.label_hits = self.label_hits + 1 if label == self.label else 1
            self.label = label

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name or None, "label": self.label if self.label_hits >= 2 else None,
                "visible": self.visible, "ambiguous": self.ambiguous,
                "rect": [round(float(v), 4) for v in self.observation.rect],
                "camera_xyz": np.round(self.observation.camera_xyz, 3).tolist(),
                "xyz": np.round(self.world_xyz, 3).tolist() if self.world_xyz is not None else None,
                "velocity_xyz": np.round(self.world_velocity, 3).tolist() if self.world_xyz is not None else None,
                "history": list(self.history),
                "seen_at": round(self.seen_at, 3)}


def _association_cost(track: PersonTrack, body: PersonObservation, at: float,
                      previous_center: np.ndarray) -> float | None:
    if track.name and body.name and track.name != body.name:
        return None
    if track.name and body.name == track.name:
        return -1.
    dt = at - track.seen_at
    if dt > 1.45:
        return None
    appearance = cv2.compareHist(track.observation.appearance, body.appearance, cv2.HISTCMP_BHATTACHARYYA)
    same_world = track.world_xyz is not None and body.world_xyz is not None and at - track.world_at <= 1.45
    if same_world:
        world_dt = min(.8, at - track.world_at)
        prediction = track.world_xyz + track.world_velocity * world_dt
        delta = float(np.linalg.norm(prediction - body.world_xyz))
        gate = .75 + 1.5 * world_dt + .09 * min(12., body.camera_xyz[2])
        if delta > gate or appearance > .66:
            return None
        return .7 * (delta / gate) + .55 * appearance
    predicted = previous_center + track.velocity * min(.45, dt)
    displacement = float(np.linalg.norm(body.center - predicted))
    height_a, height_b = track.observation.rect[3], body.rect[3]
    gate = .075 + .13 * min(dt, .8) + .3 * max(height_a, height_b)
    size_change = abs(math.log(height_b / height_a))
    if displacement > gate or appearance > .56 or size_change > .72:
        return None
    return .65 * (displacement / gate) + .65 * appearance + .24 * size_change


class PersonTracks:
    def __init__(self) -> None:
        self.tracks: dict[int, PersonTrack] = {}
        self.next_id = 1

    def update(self, observations: list[PersonObservation], at: float, *, yaw: float = 0., fov: float = 90.) -> None:
        self.tracks = {key: t for key, t in self.tracks.items() if at - t.seen_at <= 3.}
        centers = {key: track.observation.center for key, track in self.tracks.items()}
        if abs(yaw) > 2.:
            focal = .5 / math.tan(math.radians(fov) / 2)
            for key, center in centers.items():
                if self.tracks[key].visible:
                    bearing = math.atan2(center[0] - .5, focal) - math.radians(yaw)
                    center[0] = .5 + focal * math.tan(float(np.clip(bearing, -1.5, 1.5)))
        for track in self.tracks.values():
            track.visible = False
            track.ambiguous = False
        label_owners: dict[str, set[int]] = {}
        for key, track in self.tracks.items():
            if track.label_hits >= 2:
                label_owners.setdefault(track.label, set()).add(key)
        costs = {}
        for key, track in self.tracks.items():
            for index, body in enumerate(observations):
                owners = label_owners.get(body.label, set())
                if not body.name and len(owners) == 1 and key not in owners:
                    continue
                cost = _association_cost(track, body, at, centers[key])
                if cost is not None:
                    costs[key, index] = cost
        per_track = {key: sorted((cost, i) for (tid, i), cost in costs.items() if tid == key) for key in self.tracks}
        per_body = [sorted((cost, key) for (key, index), cost in costs.items() if index == i)
                    for i in range(len(observations))]
        matched = set()
        for key, ranked in per_track.items():
            if not ranked:
                continue
            self.tracks[key].ambiguous = True
            cost, index = ranked[0]
            reverse = per_body[index]
            body = observations[index]
            x, y, w, h = body.rect
            covered = [other for _, other in reverse if x <= centers[other][0] <= x + w
                       and y <= centers[other][1] <= y + h and w >= 1.35 * self.tracks[other].observation.rect[2]]
            # Abstain when two assignments are close, including merged silhouettes.
            if (len(covered) > 1 or reverse[0][1] != key or (len(ranked) > 1 and ranked[1][0] - cost < .11)
                    or (len(reverse) > 1 and reverse[1][0] - cost < .11)):
                continue
            self.tracks[key].update(body, at, centers[key])
            matched.add(index)
        for index, body in enumerate(observations):
            if index in matched or per_body[index]:
                continue
            track = PersonTrack(self.next_id, body, at, name=body.name,
                                world_xyz=body.world_xyz, world_at=at if body.world_xyz is not None else 0.)
            track.record_position()
            track.record_label(body.label)
            self.tracks[track.id] = track
            self.next_id += 1
