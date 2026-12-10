"""Verify that video frames and model snapshots stay in capture order."""

from __future__ import annotations

import json
import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mapping import SceneMapper  # noqa: E402
from src.nameplate import Nameplate  # noqa: E402
from src.ocr_engine import TextBox  # noqa: E402
from src.recording import FollowRecording  # noqa: E402
from src.semantic import GROUND, PERSON, STRUCTURE, clear_screen_overlay  # noqa: E402


class RecordingTests(unittest.TestCase):
    def test_mapped_view_and_missing_model_are_both_recorded(self):
        frame = np.random.default_rng(8).integers(0, 255, (252, 448, 3), dtype=np.uint8)
        depth = np.full(frame.shape[:2], 4, dtype=np.float32)
        depth[0, :3] = [np.nan, 2.375, 20.25]
        person = np.zeros_like(depth)
        person[96:159, 203:248] = 1.
        labels = np.full(frame.shape[:2], STRUCTURE, dtype=np.uint8)
        labels[164:, :] = GROUND
        labels[person > 0] = PERSON
        mapper = SceneMapper()
        mapper.model = SimpleNamespace(width=448, height=252, predict=lambda _frame: depth)
        mapper.segmenter = SimpleNamespace(predict_scene=lambda _frame: (person, labels))
        phase = "following"
        with tempfile.TemporaryDirectory() as root:
            recording = FollowRecording(Path(root) / "clip", {"fps": 4}, lambda: phase)
            recording.target = "Alice"
            mapper.set_recording(recording)
            plate = Nameplate((202, 69, 46, 18), "Alice", .9, track_id=5)
            box = TextBox(np.float32([[202, 69], [248, 69], [248, 87], [202, 87]]), "Alice", .91)
            try:
                mapper.submit(frame, [plate], 90, epoch=mapper.capture_epoch(), track_people=True,
                              target_name="Alice", verify_name=lambda name: name == "Alice",
                              verified_ids={5}, captured_at=500., ocr_candidates=[box])
                time.sleep(.42)
                phase = "reacquiring"
                mapper.submit(frame, [], 90, epoch=None, captured_at=500.42)
            finally:
                mapper.set_recording(None)
                recording.finish({"status": "lost"})
            status = recording.status()
            self.assertTrue(status["ready"])
            self.assertIsNone(status["error"])
            timeline = [json.loads(line) for line in Path(status["timeline"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["state"] for row in timeline], ["aligned", "model_unavailable"])
            self.assertEqual([row["captured_at"] for row in timeline], [500., 500.42])
            self.assertEqual(timeline[0]["target_state"], "target_visible")
            self.assertTrue(timeline[0]["tracks"][0]["target"])
            self.assertEqual(timeline[1]["phase"], "reacquiring")
            self.assertNotIn("camera_to_map", timeline[1])
            self.assertNotIn("semantic_mask_file", timeline[1])
            self.assertNotIn("depth_file", timeline[1])
            with ZipFile(status["model_archive"]) as archive:
                mask = cv2.imdecode(np.frombuffer(archive.read(timeline[0]["semantic_mask_file"]), np.uint8),
                                    cv2.IMREAD_GRAYSCALE)
                clear_screen_overlay(labels)
                np.testing.assert_array_equal(mask, labels)
                encoded_depth = cv2.imdecode(np.frombuffer(archive.read(timeline[0]["depth_file"]), np.uint8),
                                             cv2.IMREAD_UNCHANGED)
                self.assertEqual(encoded_depth.dtype, np.uint16)
                self.assertEqual(encoded_depth.shape, depth.shape)
                np.testing.assert_array_equal(encoded_depth[0, :3], [0, 2375, 20250])
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(manifest["depth"]["metres_per_value"], .001)
                points = np.load(io.BytesIO(archive.read(timeline[0]["world_snapshot_file"])), allow_pickle=False)
                self.assertEqual(set(points[:, 3]), {GROUND, STRUCTURE})
            self.assertIn("property uchar class_id", Path(status["world_ply"]).read_text(encoding="ascii"))
            video = cv2.VideoCapture(status["video"])
            try:
                self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(timeline))
                self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), 448)
                self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)), 252)
                self.assertTrue(video.read()[0])
            finally:
                video.release()
            model_video = cv2.VideoCapture(status["model_video"])
            try:
                self.assertEqual(int(model_video.get(cv2.CAP_PROP_FRAME_COUNT)), len(timeline))
                self.assertEqual(int(model_video.get(cv2.CAP_PROP_FRAME_WIDTH)), 1344)
                self.assertTrue(model_video.read()[0])
            finally:
                model_video.release()


if __name__ == "__main__":
    unittest.main()
