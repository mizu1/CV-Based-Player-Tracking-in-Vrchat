"""Track identity with motion, camera movement and ambiguous occlusion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.person_tracking import PersonObservation, PersonTracks  # noqa: E402


def person(x: float, world_x: float | None, color: int, name: str = "",
           width: float = .085) -> PersonObservation:
    appearance = np.zeros(12, dtype=np.float32)
    appearance[color] = 1.
    position = np.array([world_x, 0., 4.]) if world_x is not None else None
    return PersonObservation((x - width / 2, .45, width, .28), np.array([0., 0., 4.]), appearance, name, position)


class PersonTrackingTests(unittest.TestCase):
    def test_two_people_cross_without_ocr_and_keep_identity(self):
        tracks = PersonTracks()
        tracks.update([person(.35, -1.1, 1, "Alice"), person(.65, 1.1, 2)], 10.)
        tracks.update([person(.43, -.45, 1), person(.57, .45, 2)], 10.3)
        tracks.update([person(.43, -.65, 2), person(.57, .6, 1)], 10.6)
        alice, other = tracks.tracks.values()
        self.assertEqual(alice.name, "Alice")
        self.assertTrue(alice.visible and other.visible)
        self.assertGreater(alice.observation.center[0], other.observation.center[0])
        self.assertGreater(alice.world_velocity[0], 0.)
        self.assertEqual(len(alice.history), 3)

    def test_merged_silhouette_does_not_steal_name(self):
        tracks = PersonTracks()
        tracks.update([person(.44, -.4, 1, "Alice"), person(.56, .4, 1)], 10.)
        tracks.update([person(.47, -.2, 1), person(.53, .2, 1)], 10.3)
        tracks.update([person(.50, 0., 1, width=.18)], 10.6)
        self.assertFalse(tracks.tracks[1].visible)
        self.assertFalse(tracks.tracks[2].visible)
        self.assertEqual(len(tracks.tracks), 2)

    def test_measured_camera_turn_compensates_image_matching(self):
        tracks = PersonTracks()
        tracks.update([person(.64, None, 1, "Alice")], 10.)
        tracks.update([person(.36, None, 1)], 10.25, yaw=31.3)
        target = tracks.tracks[1]
        self.assertTrue(target.visible)
        self.assertEqual(target.name, "Alice")
        self.assertEqual(target.hits, 2)
        self.assertLess(abs(target.velocity[0]), .12)

    def test_name_is_never_taken_from_unverified_observation(self):
        tracks = PersonTracks()
        tracks.update([person(.5, 0., 1)], 10.)
        tracks.update([person(.5, 0., 1)], 10.25)
        self.assertEqual(tracks.tracks[1].name, "")
        tracks.update([person(.5, 0., 1, "Alice")], 10.5)
        self.assertEqual(tracks.tracks[1].name, "Alice")

    def test_repeated_other_label_blocks_target_substitution(self):
        tracks = PersonTracks()
        for at in (10., 10.3):
            other = person(.74, 1.8, 1)
            other.label = "Bob"
            tracks.update([person(.45, 0., 1, "Alice"), other], at)
        substitute = person(.47, .1, 1)
        substitute.label = "Bob"
        tracks.update([substitute], 10.6)
        self.assertFalse(tracks.tracks[1].visible)
        self.assertEqual(tracks.tracks[1].name, "Alice")

    def test_unique_verified_name_resolves_close_candidates(self):
        tracks = PersonTracks()
        tracks.update([person(.5, 0., 1, "Alice")], 10.)
        tracks.update([person(.50, .04, 1), person(.57, .22, 1, "Alice")], 10.25)
        self.assertTrue(tracks.tracks[1].visible)
        self.assertAlmostEqual(tracks.tracks[1].observation.center[0], .57)


if __name__ == "__main__":
    unittest.main()
