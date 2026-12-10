"""Road search tests with synthetic views and an isolated movement controller."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.follower import FollowConfig, TargetFollower  # noqa: E402
from src.nameplate import Nameplate  # noqa: E402
from src.road import estimate_road, ground_view_changed  # noqa: E402


def corridor() -> np.ndarray:
    frame = np.full((180, 320, 3), 36, np.uint8)
    corners = np.array([(57, 176), (130, 98), (191, 98), (268, 176)])
    cv2.fillPoly(frame, [corners], (120, 122, 126))
    return frame


class RoadTests(unittest.TestCase):
    def test_edges_and_ground_allow_only_clear_corridor(self):
        frame = corridor()
        clear = estimate_road(frame)
        self.assertIsNotNone(clear)
        self.assertTrue(clear.straight_ahead)
        self.assertAlmostEqual(clear.far_center, 0.5, delta=0.02)
        self.assertTrue(clear.agrees_with(estimate_road(cv2.resize(frame, (640, 360)))))

        blocked = frame.copy()
        blocked[124:146, 70:250] = 20
        self.assertIsNone(estimate_road(blocked))
        partial = frame.copy()
        partial[119:143, 145:177] = 20
        route = estimate_road(partial)
        self.assertFalse(route is not None and route.straight_ahead)
        self.assertIsNone(estimate_road(np.full_like(frame, 110)))
        self.assertIsNone(estimate_road(frame // 10))

    def test_motion_progress_ignores_changes_outside_ground(self):
        frame = corridor()
        changed = frame.copy()
        changed[:100] = 255
        self.assertFalse(ground_view_changed(frame, changed))
        changed[112:151, 121:195] = 150
        self.assertTrue(ground_view_changed(frame, changed))


class SearchRoadTests(unittest.TestCase):
    def setUp(self):
        self.frame = corridor()
        capture = SimpleNamespace(region=SimpleNamespace(width=320, height=180), grab=Mock(return_value=self.frame))
        self.live = SimpleNamespace(last_frame=self.frame, capture=capture)
        self.controls = Mock()
        self.follower = TargetFollower(self.live, self.controls, FollowConfig(settle_s=0), log=lambda *_: None)
        self.follower._match_view = Mock(return_value=None)

    def test_try_one_step_and_stop_when_ground_does_not_move(self):
        target, _ = self.follower._search_along_road(time.time() + 1)
        self.assertIsNone(target)
        self.controls.tap.assert_called_once_with("W", 0.22)
        self.follower._match_view.assert_called_once()

    def test_find_name_after_step(self):
        expected = Nameplate((140, 74, 40, 18), "Target", 0.98)
        self.follower._match_view.return_value = expected
        actual, _ = self.follower._search_along_road(time.time() + 1)
        self.assertIs(actual, expected)
        self.controls.tap.assert_called_once_with("W", 0.22)

    def test_require_two_matching_observations(self):
        self.live.capture.grab.return_value = np.zeros_like(self.frame)
        self.follower._search_along_road(time.time() + 1)
        self.controls.tap.assert_not_called()
        self.controls.rotate.assert_not_called()

    def test_relock_uses_clear_road_before_looking_elsewhere(self):
        expected = Nameplate((140, 74, 40, 18), "Target", 0.98)
        self.follower._match_view.side_effect = [None, expected]
        target = self.follower._search_near_last_seen(time.time() + 1)
        self.assertIs(target, expected)
        self.controls.tap.assert_called_once_with("W", 0.22)
        self.controls.rotate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
