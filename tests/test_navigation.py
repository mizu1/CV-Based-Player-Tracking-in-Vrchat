"""Semantic ground maps and the bounded OCR relock loop, with no game input."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.follower import FollowConfig, TargetFollower  # noqa: E402
from src.nameplate import Nameplate  # noqa: E402
from src.navigation import BLOCKED, FREE, GroundMap, Route, SemanticNavigator, project_ground  # noqa: E402


class GroundMapTests(unittest.TestCase):
    def test_projected_ground_has_a_forward_route_and_explicit_obstacles(self):
        ground = np.ones((288, 512), dtype=bool)
        blocked = np.zeros_like(ground)
        grid = project_ground(ground, blocked, 16 / 9, 90, 0.50)
        self.assertGreater(grid.route().distance, 2)
        self.assertTrue(grid.route().advance)
        self.assertEqual(len(grid.to_dict()["rows"]), len(grid.depth))

        blocked[215:260, :] = True
        grid = project_ground(ground, blocked, 16 / 9, 90, 0.50)
        self.assertTrue(np.any(grid.cells == BLOCKED))
        self.assertIsNone(grid.route())

    def test_route_checks_connectivity_clearance_and_minimum_turn(self):
        lateral = np.arange(-22, 23) * 0.15
        depth = np.arange(2.0, 5.0, 0.15)
        cells = np.full((len(depth), len(lateral)), FREE, dtype=np.uint8)
        # There is an unobstructed left route after walking out of the near area.
        cells[5:, 20:] = BLOCKED
        grid = GroundMap(cells, lateral, depth)
        route = grid.route(minimum_turn=28.5)
        self.assertIsNotNone(route)
        self.assertLessEqual(route.yaw, -28.5)

        # An isolated patch beyond the obstruction must not qualify by itself.
        cells[2:5, :] = BLOCKED
        self.assertIsNone(grid.route(minimum_turn=28.5))

    def test_two_frames_must_agree_to_authorize_ground(self):
        navigator = SemanticNavigator()
        shape = (288, 512)
        first, second = np.empty((*shape, 3)), np.empty((*shape, 3))
        ground, unknown, obstacle = np.full(shape, 0.95), np.full(shape, 0.15), np.full(shape, 0.9)
        navigator.segmenter = SimpleNamespace(provider="test", predict=Mock(side_effect=[
            (ground, unknown), (ground, obstacle), (ground, unknown), (ground, unknown),
        ]))
        self.assertIsNone(navigator.plan(first, second, 90))
        self.assertIsNotNone(navigator.status(include_map=True).get("map"))
        self.assertTrue(navigator.plan(first, second, 90).advance)


class SemanticRelockTests(unittest.TestCase):
    def setUp(self):
        frame = np.zeros((180, 320, 3), np.uint8)
        capture = SimpleNamespace(region=SimpleNamespace(width=320, height=180), grab=lambda: frame)
        live = SimpleNamespace(last_frame=frame, capture=capture)
        self.controls = Mock()
        self.navigator = Mock(ready=True)
        self.follower = TargetFollower(live, self.controls, FollowConfig(settle_s=0), navigator=self.navigator)

    def test_semantic_route_reaches_ocr_even_with_no_visible_edges(self):
        target = Nameplate((110, 70, 60, 20), "Alice", 0.99)
        self.navigator.plan.return_value = Route(0.0, 1.2)
        self.follower._match_view = Mock(return_value=target)
        selected, _ = self.follower._search_along_road(time.time() + 1)
        self.assertIs(selected, target)
        self.controls.tap.assert_called_once_with("W", 0.22)
        self.assertIn("road: forward (bisenet)", self.follower._moves)

    def test_uncertain_prediction_cannot_fall_back_to_a_forward_pulse(self):
        self.navigator.plan.return_value = None
        self.follower._search_along_road(time.time() + 1)
        self.controls.tap.assert_not_called()
        self.controls.rotate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
