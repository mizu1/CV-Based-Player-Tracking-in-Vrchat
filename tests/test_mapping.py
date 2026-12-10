"""Depth projection, pose alignment and player map regressions."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mapping import NamedBox, Reconstruction, SceneMapper, intrinsics, relative_pose  # noqa: E402
from src.nameplate import NameplateLocator  # noqa: E402
from src.pipeline import LiveLocator  # noqa: E402
from src.world_log import WorldLog  # noqa: E402


class MappingTests(unittest.TestCase):
    def test_rgb_depth_pose_recovers_reference_coordinates(self):
        rng = np.random.default_rng(42)
        world = rng.uniform((-1.5, -1.0, 3.0), (1.5, 1.0, 7.0), (90, 3))
        camera = intrinsics(448, 252, 90)
        rotation = np.array([0.01, 0.16, -0.01])
        translation = np.array([-0.3, 0.02, 0.09])
        pixels, _ = cv2.projectPoints(world, rotation, translation, camera, None)
        pixels = pixels.reshape(-1, 2)
        pixels[:8] += 40
        pose, inliers = relative_pose(world, pixels, camera)
        self.assertGreaterEqual(inliers, 75)
        expected_rotation = cv2.Rodrigues(rotation)[0]
        np.testing.assert_allclose(pose[:3, :3], expected_rotation.T, atol=0.015)
        np.testing.assert_allclose(pose[:3, 3], -expected_rotation.T @ translation, atol=0.035)
        self.assertIsNone(relative_pose(world[:8], pixels[:8], camera))

    def test_player_uses_depth_below_nameplate_and_is_excluded_from_static_cloud(self):
        rng = np.random.default_rng(2026)
        frame = rng.integers(0, 255, (252, 448, 3), dtype=np.uint8)
        depths = np.full(frame.shape[:2], 7.0, dtype=np.float32)
        label = np.zeros_like(depths)
        depths[86:138, 203:246] = 3.0
        label[86:138, 203:246] = 1.0
        scene = Reconstruction()
        scene.update(np.zeros_like(frame), depths, label, [], 90, time.time())
        self.assertEqual(scene.aligned, 0)
        self.assertFalse(scene.voxels)

        alice = NamedBox("Alice", (0.44, 0.22, 0.12, 0.055))
        scene.update(frame, depths, label, [alice], 90, time.time())
        self.assertEqual(scene.aligned, 1)
        self.assertTrue(scene.voxels)
        self.assertAlmostEqual(scene.players["alice"]["xyz"][2], 3.0)
        self.assertTrue(all(point[2] == 7.0 for point in scene.voxels.values()))

        moved = cv2.warpAffine(frame, np.float32([[1, 0, -13], [0, 1, 0]]), (448, 252))
        scene.update(moved, np.full_like(depths, 7), np.zeros_like(label), [], 90, time.time())
        self.assertTrue(scene.latest_aligned)
        self.assertGreater(scene.inliers, 14)
        self.assertGreater(scene.pose[0, 3], 0.2)
        self.assertIn("alice", scene.players)

        mapper = SceneMapper()
        mapper.scene = scene
        self.assertIsNotNone(mapper.bearing("Alice"))
        self.assertIsNone(mapper.bearing("Alice", after=time.time() + 1))
        scene.camera_people = [{"name": "Alice", "camera_xyz": [0.0, 0.2, 3.4]}]
        scene.latest_aligned = False
        match_alice = lambda name: name == "Alice"
        self.assertAlmostEqual(mapper.player_distance(match_alice, 0), 3.4)
        self.assertIsNone(mapper.player_distance(match_alice, 25))
        self.assertIsNone(mapper.player_distance(match_alice, 0, after=time.time() + 1))
        self.assertIn("format ascii 1.0", mapper.export_ply())
        self.assertIn("255 221 45", mapper.export_ply())
        mapper.reset()
        self.assertIsNone(mapper.export_ply())


class WorldScopedMappingTests(unittest.TestCase):
    WORLD = "wrld_77777777-7777-7777-7777-777777777777"
    NEXT_WORLD = "wrld_88888888-8888-8888-8888-888888888888"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "output_log_2026-12-10_00-20-16.txt"
        self.mapper = SceneMapper()
        self.mapper.world_log = WorldLog(self.log.parent)
        self.mapper.model = Mock(width=448, height=252, provider="test")
        self.mapper.segmenter = Mock()

    def log_event(self, message, *, complete=True):
        with self.log.open("ab") as log:
            log.write(f"2026.12.10 00:20:31 Debug      -  [Behaviour] {message}".encode())
            if complete:
                log.write(b"\r\n")

    def join(self, world, instance, name="测试世界"):
        self.log_event(f"Entering Room: {name}")
        self.log_event(f"Joining {world}:{instance}")
        self.log_event("Finished entering world.")

    def populate(self):
        scene = self.mapper.scene
        scene.voxels[(0, 0, 0)] = [0, 0, 1, 20, 40, 60]
        scene.players["alice"] = {"name": "Alice", "xyz": [1, 0, 2], "seen_at": time.time()}
        scene.latest_aligned = True
        scene.pose = np.eye(4)
        scene.last_seen = time.time()

    def test_world_switch_hides_old_map_while_loading_and_rejects_old_worker(self):
        self.join(self.WORLD, "12345~private(private-instance-token)", "旧世界")
        epoch = self.mapper.capture_epoch()
        self.assertIsNotNone(epoch)
        self.populate()
        self.assertIsNotNone(self.mapper.bearing("Alice"))
        self.assertIsNotNone(self.mapper.export_ply())
        self.assertNotIn("private-instance-token", repr(self.mapper.status()))

        self.log_event(f"Destination set: {self.NEXT_WORLD}:98765")
        self.assertIsNone(self.mapper.bearing("Alice"))
        self.assertIsNone(self.mapper.capture_epoch())
        self.assertIsNone(self.mapper.export_ply())
        loading = self.mapper.status(points=10)
        self.assertEqual(loading["world"]["state"], "loading")
        self.assertEqual(loading["people"], [])
        self.assertEqual(loading["latest_camera_people"], [])
        self.assertIsNone(loading["camera_to_map"])

        self.join(self.NEXT_WORLD, "98765", "新世界")
        frame = np.zeros((252, 448, 3), dtype=np.uint8)
        self.mapper._observe(frame, [], 90, 16 / 9, time.time(), epoch)
        snapshot = self.mapper.status(points=10)
        self.assertEqual(snapshot["world"], {"state": "active", "id": self.NEXT_WORLD, "name": "新世界"})
        self.assertEqual(snapshot["voxels"], 0)
        self.assertIsNone(snapshot["error"])

    def test_frame_captured_before_same_world_room_change_is_dropped(self):
        self.join(self.WORLD, "12345")
        self.mapper.capture_epoch()
        self.populate()
        frame = np.zeros((252, 448, 3), dtype=np.uint8)
        engine = Mock()
        engine.detect.return_value = []
        capture = Mock()
        live = LiveLocator(engine, NameplateLocator(), capture, mapper=self.mapper)

        def switch_during_capture():
            self.log_event("OnLeftRoom")
            self.join(self.WORLD, "67890")
            return frame

        capture.grab.side_effect = switch_during_capture
        with patch("src.mapping.threading.Thread") as worker:
            live.scan()
            worker.assert_not_called()
            self.assertIsNone(self.mapper.bearing("Alice"))
            capture.grab.side_effect = None
            capture.grab.return_value = frame
            live.scan(map_keyframe=True)
            worker.return_value.start.assert_called_once()

    def test_partial_finish_and_new_client_log(self):
        self.log_event(f"Joining {self.WORLD}:12345")
        self.log_event("Finished entering world.", complete=False)
        self.assertIsNone(self.mapper.capture_epoch())
        with self.log.open("ab") as log:
            log.write(b"\r\n")
        self.assertIsNotNone(self.mapper.capture_epoch())
        self.populate()

        restarted = self.log.with_name("output_log_2026-12-10_00-30-00.txt")
        restarted.touch()
        self.assertEqual(self.mapper.status(points=10)["world"]["state"], "unknown")
        self.assertIsNone(self.mapper.export_ply())
        restarted.unlink()
        self.assertIsNone(self.mapper.capture_epoch())


if __name__ == "__main__":
    unittest.main()
