"""Coarse spatial classes for the ADE20K BiSeNet output."""

from __future__ import annotations

import numpy as np


UNKNOWN, GROUND, STRUCTURE, STAIRS, OBJECT, PLANT, WATER, SKY, PERSON = range(9)
CLASS_NAMES = ("unknown", "ground", "structure", "stairs", "object or other", "vegetation", "water", "sky", "person")
# RGB colors are shared by the mask, the replay, and the exported point cloud.
PALETTE = np.array([(107, 117, 134), (65, 220, 150), (108, 163, 251), (255, 173, 78),
                    (192, 139, 241), (134, 215, 73), (50, 205, 237), (136, 211, 249),
                    (252, 94, 125)], dtype=np.uint8)

# ADE20K training indexes are zero-based (objectInfo150.txt is one-based).
ADE_CLASSES = np.full(150, OBJECT, dtype=np.uint8)
for group, ids in {
    GROUND: (3, 6, 11, 13, 28, 29, 46, 52, 54, 91, 94, 140),
    STRUCTURE: (0, 1, 5, 8, 14, 25, 32, 38, 42, 48, 51, 58, 61, 79, 84, 86, 88, 93, 95, 101, 106, 114),
    STAIRS: (53, 59, 96, 121),
    PLANT: (4, 9, 17, 66, 72),
    WATER: (21, 26, 60, 104, 109, 113, 128),
    SKY: (2,),
    PERSON: (12,),
}.items():
    ADE_CLASSES[list(ids)] = group


def classify(ground: np.ndarray, obstacle: np.ndarray, person: np.ndarray,
             classes: np.ndarray | None = None, confidence: np.ndarray | None = None) -> np.ndarray:
    if classes is not None and confidence is not None:
        labels = np.where(confidence >= .36, ADE_CLASSES[classes], UNKNOWN).astype(np.uint8)
    else:
        labels = np.where(obstacle >= .62, OBJECT, UNKNOWN).astype(np.uint8)
    labels[(labels == UNKNOWN) & (ground >= .52)] = GROUND
    labels[person >= .46] = PERSON
    return labels


def clear_screen_overlay(labels: np.ndarray) -> None:
    # These fixed screen overlays do not describe geometry in the world.
    height, width = labels.shape
    labels[:int(height * .23), :int(width * .16)] = UNKNOWN
    labels[:int(height * .34), int(width * .77):] = UNKNOWN
    labels[int(height * .94):, :] = UNKNOWN


def scene_ply(points: np.ndarray) -> str:
    """Write XYZ in estimated metres and a category per static voxel."""
    rows = np.empty((len(points), 7), dtype=np.float32)
    rows[:, :3] = points[:, :3]
    rows[:, 3:6] = PALETTE[points[:, 3].astype(np.uint8)]
    rows[:, 6] = points[:, 3]
    header = [
        "ply", "format ascii 1.0", "comment Camera-anchored map in estimated metres, y down",
        *(f"comment class {index}: {name}" for index, name in enumerate(CLASS_NAMES)),
        f"element vertex {len(points)}", "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue", "property uchar class_id", "end_header",
    ]
    body = "\n".join("%0.3f %0.3f %0.3f %d %d %d %d" % tuple(row) for row in rows)
    return "\n".join(header) + "\n" + body + "\n"
