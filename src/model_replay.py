"""Render and archive the actual semantic model of each recorded observation."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from .semantic import CLASS_NAMES, PALETTE, PERSON, UNKNOWN, scene_ply


MODEL_PANELS = 3
DEPTH_NEAR, DEPTH_FAR = .3, 18.
DEPTH_SCALE_M = .001


class ModelReplay:
    def __init__(self, directory: Path):
        self.directory = directory
        self.archive = ZipFile(directory / "model.zip", "w", compression=ZIP_DEFLATED, compresslevel=3)
        self.saved_world: tuple[int, int] | None = None
        self.world: np.ndarray | None = None

    def write(self, frame_index: int, model: dict) -> dict:
        files = {}
        mask = model.get("semantic_mask")
        if mask is not None:
            ok, encoded = cv2.imencode(".png", mask)
            if ok:
                files["semantic_mask_file"] = f"masks/{frame_index:06d}.png"
                self.archive.writestr(files["semantic_mask_file"], encoded.tobytes())
        depth = model.get("camera_depth")
        if depth is not None:
            millimetres = np.zeros(depth.shape, dtype=np.uint16)
            valid = np.isfinite(depth) & (depth > 0) & (depth <= np.iinfo(np.uint16).max * DEPTH_SCALE_M)
            millimetres[valid] = np.maximum(1., np.rint(depth[valid] / DEPTH_SCALE_M)).astype(np.uint16)
            ok, encoded = cv2.imencode(".png", millimetres)
            if ok:
                files["depth_file"] = f"depth/{frame_index:06d}.png"
                self.archive.writestr(files["depth_file"], encoded.tobytes())
        points = model.get("world_points")
        if points is not None and len(points):
            version = (model["map_generation"], model["map_revision"])
            filename = f"world/{version[0]}-{version[1]}.npy"
            if version != self.saved_world:
                quantized = np.column_stack((np.rint(points[:, :3] * 100), points[:, 3])).astype("<i4")
                buffer = io.BytesIO()
                np.save(buffer, quantized, allow_pickle=False)
                self.archive.writestr(filename, buffer.getvalue())
                self.saved_world = version
                self.world = points
            files["world_snapshot_file"] = filename
        return files

    def close(self) -> None:
        try:
            self.archive.writestr("manifest.json", json.dumps({
                "mask": "8-bit grayscale PNG; values are class IDs; filenames are video frame numbers",
                "depth": {"encoding": "16-bit grayscale PNG", "metres_per_value": DEPTH_SCALE_M,
                          "invalid_value": 0, "coordinates": "estimated camera-forward depth (Z)",
                          "display_range_metres": [DEPTH_NEAR, DEPTH_FAR]},
                "point_columns": ["x_cm", "y_cm", "z_cm", "class_id"],
                "coordinates": "local to the first aligned camera in each map generation, y points down",
                "classes": [{"id": index, "name": name, "rgb": PALETTE[index].tolist()}
                            for index, name in enumerate(CLASS_NAMES)],
                "timeline": "See timeline.jsonl alongside this file for frame references, camera poses and people.",
            }, indent=2))
            if self.world is not None:
                (self.directory / "world.ply").write_text(scene_ply(self.world), encoding="ascii")
        finally:
            self.archive.close()


def render_model(image: np.ndarray, model: dict, elapsed: float) -> np.ndarray:
    height, width = image.shape[:2]
    labels = model.get("semantic_mask")
    if labels is None:
        left = np.uint8(image * .35)
        _text(left, "No semantic observation for this frame", (16, height // 2))
    else:
        labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        colors = PALETTE[labels, ::-1]
        opacity = np.where(labels == UNKNOWN, .19, .72)[..., None]
        left = np.uint8(image * (1 - opacity) + colors * opacity)
    _header(left, "IMAGE SEMANTICS")
    _legend(left)

    middle = _depth_panel(image.shape[:2], model.get("camera_depth"))

    right = np.full((height, width, 3), (21, 24, 31), dtype=np.uint8)
    points = model.get("world_points")
    if points is not None and len(points):
        _draw_world(right, points, model)
    else:
        _text(right, "No reconstructed world for this frame", (16, height // 2))
    state = "aligned" if model.get("camera_to_map") else "no aligned camera"
    if model.get("world_held"):
        state = "last map, no new observation"
    _header(right, f"3D WORLD  {state.upper()}  {elapsed:.1f}s")
    return np.hstack((left, middle, right))


def _depth_color(depth: np.ndarray) -> np.ndarray:
    values = np.clip(depth, DEPTH_NEAR, DEPTH_FAR) / DEPTH_NEAR
    scale = np.log(values) / math.log(DEPTH_FAR / DEPTH_NEAR)
    return cv2.applyColorMap(np.uint8(np.rint((1. - scale) * 255)), cv2.COLORMAP_TURBO)


def _depth_panel(size: tuple[int, int], depth: np.ndarray | None) -> np.ndarray:
    height, width = size
    panel = np.full((height, width, 3), (19, 24, 33), dtype=np.uint8)
    if depth is None:
        _text(panel, "No depth observation for this frame", (16, height // 2))
    else:
        valid = np.isfinite(depth) & (depth > 0)
        image = _depth_color(np.where(valid, depth, DEPTH_FAR))
        image[~valid] = (0, 0, 0)
        panel = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    _header(panel, "CAMERA DEPTH  ESTIMATED METRES")
    cv2.rectangle(panel, (0, height - 31), (width, height), (13, 18, 26), -1)
    left, right = 17, width - 19
    depths = np.geomspace(DEPTH_NEAR, DEPTH_FAR, right - left)
    panel[height - 27:height - 21, left:right] = _depth_color(depths[None])
    for value in (DEPTH_NEAR, 1., 2., 4., 8., DEPTH_FAR):
        offset = math.log(value / DEPTH_NEAR) / math.log(DEPTH_FAR / DEPTH_NEAR)
        x = left + round(offset * (right - left - 1))
        cv2.line(panel, (x, height - 21), (x, height - 17), (210, 222, 233), 1)
        _text(panel, f"{value:g}", (x - 6, height - 5), .33)
    return panel


def _text(image: np.ndarray, text: str, at: tuple[int, int], scale: float = .41) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (225, 234, 243), 1, cv2.LINE_AA)


def _header(image: np.ndarray, label: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (13, 18, 26), -1)
    _text(image, label, (9, 15), .43)


def _legend(image: np.ndarray) -> None:
    height, width = image.shape[:2]
    labels = ("Unknown", "Ground", "Structure", "Stairs", "Other", "Vegetation", "Water", "Sky", "Person")
    cv2.rectangle(image, (0, height - 30), (width, height), (13, 18, 26), -1)
    for index, label in enumerate(labels):
        x = 7 + (index % 5) * 88
        y = height - 18 + (index // 5) * 13
        color = tuple(int(channel) for channel in PALETTE[index, ::-1])
        cv2.rectangle(image, (x, y - 7), (x + 8, y + 1), color, -1)
        _text(image, label, (x + 12, y), .32)


def _draw_world(image: np.ndarray, cloud: np.ndarray, model: dict) -> None:
    height, width = image.shape[:2]
    angle, tilt = math.radians(37), math.radians(28)
    # Translate into a fixed oblique orthographic view of the reconstructed world.
    right = np.array([math.cos(angle), 0, -math.sin(angle)])
    up = np.array([-math.sin(angle) * math.sin(tilt), -math.cos(tilt), -math.cos(angle) * math.sin(tilt)])
    back = np.cross(right, up)
    basis = np.column_stack((right, -up))
    reduced = cloud[::max(1, math.ceil(len(cloud) / 6500))]
    xyz = reduced[:, :3]
    uv = xyz @ basis
    lo, hi = np.quantile(uv, [.015, .985], axis=0)
    pose = model.get("camera_to_map")
    if pose:
        camera = np.asarray(pose)
        uv_camera = camera[:3, 3] @ basis
        lo, hi = np.minimum(lo, uv_camera), np.maximum(hi, uv_camera)
    bounds = np.maximum(hi - lo, 1.)
    scale = min((width - 36) / bounds[0], (height - 57) / bounds[1])
    center = (lo + hi) / 2
    origin = np.array([width / 2, height / 2 + 10])

    def project(points: np.ndarray) -> np.ndarray:
        return np.rint((points @ basis - center) * scale + origin).astype(int)

    pixels = project(xyz)
    depth_order = np.argsort(xyz @ back)
    colors = PALETTE[reduced[:, 3].astype(np.uint8), ::-1]
    for index in depth_order:
        x, y = pixels[index]
        if 0 <= x < width and 23 < y < height:
            cv2.circle(image, (x, y), 1, tuple(int(c) for c in colors[index]), -1)
    for track in model.get("tracks", []):
        if not track["visible"] or track["xyz"] is None:
            continue
        point = tuple(project(np.asarray(track["xyz"])))
        cv2.circle(image, point, 4, tuple(int(c) for c in PALETTE[PERSON, ::-1]), -1)
        _text(image, f"#{track['id']}", (point[0] + 6, point[1] - 4), .33)
    if pose:
        base = camera[:3, 3]
        tip = base + camera[:3, 2] * 1.1
        ends = np.stack([tip - camera[:3, 0] * .6, tip + camera[:3, 0] * .6, base])
        cv2.polylines(image, [project(ends).astype(np.int32)], True, (236, 247, 169), 1, cv2.LINE_AA)
        cv2.circle(image, tuple(project(base)), 3, (236, 247, 169), -1)
    _text(image, f"{len(cloud):,} voxels | estimated metres", (9, height - 7), .32)
