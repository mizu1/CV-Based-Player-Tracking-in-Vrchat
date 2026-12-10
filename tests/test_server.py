"""移动任务和急停回归测试。用假采集与假 OSC，不接触真实游戏。"""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import server  # noqa: E402
from src.mapping import SceneMapper  # noqa: E402
from src.navigation import SemanticNavigator  # noqa: E402
from src.osc_control import OscInputController  # noqa: E402


class AgentServerTests(unittest.TestCase):
    def setUp(self):
        self.live = Mock(det_only=False, frames=0)
        self.live.locator.min_hits = 2
        self.live.capture.region = SimpleNamespace(width=1920, height=1080)
        self.live.scan.return_value = (None, [], [])
        self.controls = Mock(enabled=True)
        self.session = Mock(window=None, controls=self.controls, navigator=SemanticNavigator(), mapper=SceneMapper())
        self.session.new_live.return_value = self.live
        with patch.object(server, "Session", return_value=self.session):
            self.agent = server.AgentServer({"follow": {"sweep_steps": 1, "settle_s": 0},
                                             "scout": {"settle_s": 0}})
        hotkey = patch.object(server, "emergency_stop_pressed", return_value=False)
        hotkey.start()
        self.addCleanup(hotkey.stop)

    def submit(self, kind, **params):
        code, accepted = self.agent.handle("POST", f"/{kind}", {**params, "wait": False})
        self.assertEqual(code, 202)
        self.assertIs(accepted["ok"], True)
        return accepted["task_id"]

    def status_after_completion(self, task_id):
        self.agent._jobs[task_id].thread.join(2)
        code, status = self.agent.handle("GET", f"/status?task_id={task_id}", {})
        self.assertEqual(code, 200)
        self.assertNotEqual(status["status"], "running")
        return status

    def test_idle_stop_does_not_cancel_follow_and_completed_task_can_be_queried(self):
        self.assertFalse(self.agent.handle("POST", "/stop", {})[1]["stopped"])
        task_id = self.submit("follow", name="Alice", follow_seconds=40)
        first = self.status_after_completion(task_id)
        self.assertEqual(first["status"], "not_found")
        self.assertTrue(self.live.scan.called)
        self.controls.tap.assert_not_called()

        self.assertTrue(self.agent.handle("POST", "/move", {"key": "W", "seconds": 0.1})[1]["ok"])
        self.assertEqual(self.agent.handle("GET", "/status", {})[1]["kind"], "walk")
        code, recent = self.agent.handle("GET", "/status?recent=2", {})
        self.assertEqual(code, 200)
        self.assertEqual([task["kind"] for task in recent["tasks"]], ["walk", "follow"])
        self.assertEqual({"ok": True, **recent["tasks"][1]}, first)
        self.assertEqual(self.status_after_completion(task_id), first)
        code, missing = self.agent.handle("GET", "/status?task_id=unknown", {})
        self.assertEqual(code, 404)
        self.assertEqual(missing["code"], "vrchat.move-task-not-found")
        self.assertTrue(missing["hint"])

    def test_navigation_status_is_read_only(self):
        code, status = self.agent.handle("GET", "/navigation", {})
        self.assertEqual(code, 200)
        self.assertEqual(status["mode"], "edges")
        self.assertNotIn("map", status)
        self.controls.tap.assert_not_called()

    def test_follow_status_exposes_finished_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            self.agent.cfg["recording"] = {"enabled": True, "directory": directory}
            frame = np.zeros((252, 448, 3), dtype=np.uint8)

            def follow(_job):
                self.session.mapper.submit(frame, [], 90, epoch=None)
                return {"status": "not_found"}

            job = self.agent.start_job("follow", follow)
            state = self.status_after_completion(job.id)
            self.assertTrue(state["recording"]["ready"])
            self.assertEqual(state["recording"]["frames"], 1)
            self.assertTrue(Path(state["recording"]["video"]).is_file())

    @unittest.skipUnless(sys.platform == "win32", "Windows socket bind semantics")
    def test_http_port_is_exclusive_on_windows(self):
        address = ("127.0.0.1", 0)
        handler = BaseHTTPRequestHandler
        with ThreadingHTTPServer(address, handler) as old:
            with self.assertRaises(OSError):
                server.QuietThreadingHTTPServer(old.server_address, handler)
        with server.QuietThreadingHTTPServer(address, handler) as current:
            with self.assertRaises(OSError):
                ThreadingHTTPServer(current.server_address, handler)

    def test_stop_during_scan_prevents_follow_movement(self):
        scanning, unblock = threading.Event(), threading.Event()
        self.addCleanup(unblock.set)

        def scan(**_kwargs):
            scanning.set()
            unblock.wait(2)
            return None, [], []

        self.live.scan.side_effect = scan
        task_id = self.submit("follow", name="Alice")
        self.assertTrue(scanning.wait(2))
        running = self.agent.handle("GET", f"/status?task_id={task_id}", {})[1]
        self.assertEqual(running["phase"], "searching")
        stop = self.agent.handle("POST", "/stop", {})[1]
        self.assertEqual(stop["task_id"], task_id)
        self.assertEqual(self.agent.handle("POST", "/move", {"key": "W"})[0], 409)
        unblock.set()
        self.assertEqual(self.status_after_completion(task_id)["status"], "aborted")
        self.controls.rotate.assert_not_called()
        self.controls.tap.assert_not_called()

    def test_stop_during_scout_prevents_next_pulse(self):
        turning, unblock = threading.Event(), threading.Event()
        self.addCleanup(unblock.set)

        def turn(_degrees):
            turning.set()
            unblock.wait(2)

        self.controls.rotate.side_effect = turn
        task_id = self.submit("scout")
        self.assertTrue(turning.wait(2))
        self.assertTrue(self.agent.handle("POST", "/stop", {})[1]["stopped"])
        unblock.set()
        self.assertEqual(self.status_after_completion(task_id)["status"], "aborted")
        self.controls.rotate.assert_called_once()
        self.controls.tap.assert_not_called()


class OscCancellationTests(unittest.TestCase):
    def test_follow_move_expires_without_another_vision_update(self):
        with patch("src.osc_control.OscClient"), patch("src.osc_control.atexit.register"):
            control = OscInputController()
        self.addCleanup(control._stop.set)
        released = threading.Event()
        control.client.send.side_effect = lambda address, value: released.set() if value == 0 else None
        control.sustain_follow_move("W", seconds=0.1)
        control.client.send.assert_any_call("/input/Vertical", 1.0)
        self.assertTrue(released.wait(0.5))
        control.client.send.assert_called_with("/input/Vertical", 0.0)

    def test_follow_move_cannot_restart_after_cancellation(self):
        with patch("src.osc_control.OscClient"), patch("src.osc_control.atexit.register"):
            control = OscInputController()
        self.addCleanup(control._stop.set)
        control.sustain_follow_move("W")
        control.stop_check = lambda: True
        control.release_all()
        control.client.send.reset_mock()
        control.sustain_follow_move("W")
        control.client.send.assert_not_called()

    def test_turn_estimate_matches_commanded_pulse(self):
        with patch("src.osc_control.OscClient"):
            control = OscInputController(enabled=False, turn_deg_per_sec=190, look_sign=-1)
        control.enabled = True
        with patch.object(control, "_pulse") as pulse:
            control.rotate(-12)
        self.assertAlmostEqual(control.estimate_rotation(-12), -28.5)
        self.assertAlmostEqual(pulse.call_args.args[2], 0.15)
        self.assertEqual(pulse.call_args.args[1], 1.0)

    def test_release_prevents_old_pulse_from_resending(self):
        with patch("src.osc_control.OscClient"), patch("src.osc_control.atexit.register"):
            control = OscInputController()
        self.addCleanup(control._stop.set)
        sent = threading.Event()
        packets = []

        def send(address, value):
            packets.append((address, value))
            if value:
                sent.set()

        control.client.send.side_effect = send
        pulse = threading.Thread(target=control.tap, args=("W", 1), daemon=True)
        pulse.start()
        self.assertTrue(sent.wait(2))
        control.release_all()
        pulse.join(0.5)
        self.assertFalse(pulse.is_alive())
        self.assertTrue(all(value == 0 for _, value in packets[1:]))
        control.tap("W", 0.05)
        self.assertEqual(packets[-2][1], 1.0)
        self.assertEqual(packets[-1][1], 0.0)


if __name__ == "__main__":
    unittest.main()
