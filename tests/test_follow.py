"""跟随器自测：昵称匹配、三重身份优先级、按框尺寸重接目标。

不涉及 OCR / 输入注入，直接构造 Nameplate 验证逻辑。

运行：python tests/test_follow.py
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.follower import FollowConfig, FollowResult, StopRequested, TargetFollower, TargetMatcher, normalize_name  # noqa: E402
from src.mapping import TrackedTarget  # noqa: E402
from src.nameplate import Nameplate, NameplateLocator  # noqa: E402
from src.ocr_engine import TextBox  # noqa: E402
from src.osc_control import OscInputController  # noqa: E402
from src.pipeline import LiveLocator  # noqa: E402

RESULTS: list[bool] = []


def check(name: str, ok: bool) -> None:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def plate(text: str, track_id: int, h: float = 38.0, cx: float = 900.0, cy: float = 500.0) -> Nameplate:
    w = h * 3.2
    return Nameplate((cx - w / 2, cy - h / 2, w, h), text, 0.95, track_id=track_id, hits=3)


class StubLive:
    def __init__(self) -> None:
        self.frames = 1
        self.capture = types.SimpleNamespace(region=types.SimpleNamespace(width=1920, height=1080))
        self.last_frame = np.zeros((8, 8, 3), np.uint8)
        self.last_plates: list[Nameplate] = []
        self.det_only = False
        self.locator = types.SimpleNamespace(tracks=[])

    def scan(self, **_kwargs):
        return self.last_frame, self.last_plates, []


def make_follower(target_id: int | None = None) -> TargetFollower:
    follower = TargetFollower(StubLive(), controls=types.SimpleNamespace(), cfg=FollowConfig(), log=lambda *_: None)
    follower.matcher = TargetMatcher("Kamu", 0.7)
    follower.target_id = target_id
    return follower


def check_colored_follow() -> None:
    frame = np.zeros((180, 320, 3), np.uint8)
    frame[48:68, 120:200] = (0, 150, 210)
    frame[48:68, 220:300] = (10, 180, 0)
    requested = "蜉蝣_132"
    target = TextBox(np.array([[120, 48], [200, 48], [200, 68], [120, 68]], np.float32), requested, 0.98)
    sign = TextBox(np.array([[220, 48], [300, 48], [300, 68], [220, 68]], np.float32), "蜉蝣_133", 0.99)
    visible = False
    turns, walked, phases, recognitions = [], [], [], []

    def detect(image):
        boxes = []
        marks = [(target, (0, 150, 210)), (sign, (10, 180, 0))] if visible else [(sign, (10, 180, 0))]
        for original, color in marks:
            ys, xs = np.nonzero((image == color).all(axis=2))
            if xs.size:
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                boxes.append(TextBox(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]),
                                     original.text, original.score))
        return boxes

    def recognize(_frame, boxes, **_kwargs):
        recognitions.append(len(boxes))
        return boxes

    def rotate(degrees):
        nonlocal visible
        visible = True
        turns.append(degrees)

    capture = types.SimpleNamespace(grab=lambda: frame, region=types.SimpleNamespace(width=320, height=180))
    engine = types.SimpleNamespace(detect=detect, recognize=recognize)
    settings = {"min_hits": 2, "color": {"enabled": True}, "static_ui": {"enabled": False},
                "background_locked": {"enabled": False}}
    ordinary = NameplateLocator(settings)
    ordinary.finalize([target, sign], frame)
    check("普通定位仍过滤彩色文字", not ordinary.finalize([target, sign], frame))
    controls = types.SimpleNamespace(enabled=True, focus=lambda: True, rotate=rotate,
                                     tap=lambda key, _: walked.append(key), release_all=lambda: None)
    live = LiveLocator(engine, NameplateLocator(settings), capture)
    follower = TargetFollower(live, controls, FollowConfig(sweep_steps=2, route_cycles=0, settle_s=0,
                                                           far_height=140, near_height=220), log=lambda *_: None)
    follower.on_phase = phases.append
    follower.stop_check = lambda: live.frames >= 9
    follower.run(requested, max_seconds=3)
    check("扫视看见彩色目标后留在当前朝向完成锁定", phases == ["searching", "following"] and len(turns) == 1)
    check("彩色目标持续读昵称并向目标前进", len(walked) >= 3 and set(walked) == {"W"} and len(recognitions) >= live.frames)
    check("同场景彩色近似名没有进入轨迹", [p.text for p in live.locator.tracks] == [requested])


def check_steering_and_relock() -> None:
    follower = make_follower(target_id=7)
    follower.controls = Mock(look_sign=-1, enabled=True)
    follower.cfg.det_only_when_locked = False
    follower.cfg.settle_s = 0
    follower.cfg.lost_limit = 2
    target = plate("Kamu", track_id=7, h=20, cx=1350)
    target.vx = 250
    turn = follower._aim(target)
    check("原先 300–480px 空档会触发转头", turn > 0 and follower.controls.rotate.call_count == 1)
    follower._distance(target)
    check("目标偏离时先转头再前进", not follower.controls.tap.called)
    follower.frame_size = (960, 540)
    resized = follower._aim(plate("Kamu", track_id=7, h=20, cx=675))
    check("转向按相对画面宽度计算", abs(turn - resized) < 1e-8)

    follower.frame_size = (1920, 1080)
    follower.controls.reset_mock()
    follower.live.scan = Mock(side_effect=[(None, [target], []), (None, [], []), (None, [], []), (None, [], [])])
    with patch("src.follower.time.monotonic", side_effect=[0.0, 0.0, 0.2, 0.4, 0.6]):
        result = follower.follow(target, time.time() + 3)
    check("短遮挡先等，超过容忍时间才进入重锁", result.status == "lost" and result.scans == 4)
    check("刚转向后漏检也不翻转方向或拿旧位置前进", follower.controls.look_sign == -1
          and follower.controls.rotate.call_count == 1 and not follower.controls.tap.called)

    follower.controls.reset_mock()
    follower._match_view = Mock(side_effect=[None, target])
    found = follower._search_near_last_seen(time.time() + 1)
    check("重锁先往目标最后出现的方向找，找到即停", found is target and follower.controls.rotate.call_count == 1
          and follower.controls.rotate.call_args.args[0] > 0 and not follower.controls.tap.called)
    follower.controls.reset_mock()
    follower._relock_yaw = -24.0
    follower._match_view = Mock(side_effect=[None, None, target])
    found = follower._search_near_last_seen(time.time() + 1)
    check("第一侧没找到再看另一侧", found is target
          and [call.args[0] for call in follower.controls.rotate.call_args_list] == [-30.0, 60.0])


def check_full_search_fallback() -> None:
    follower = make_follower(target_id=7)
    follower.controls = Mock(enabled=True)
    follower.cfg.settle_s = 0
    follower.cfg.relock_retries = 2
    target = plate("Kamu", 7)
    missing = FollowResult(False, "lost", "Kamu", 1.0, 10, 4)
    follower.follow = Mock(return_value=missing)
    follower._search_near_last_seen = Mock(return_value=target)
    # The target is briefly recognized during the final sweep, then disappears.
    follower._match_view = Mock(side_effect=[target, None, target, *([None] * 12)])
    result = follower.run("Kamu", max_seconds=5)
    turns = [call.args[0] for call in follower.controls.rotate.call_args_list]
    check("短暂重锁耗尽后仍完成一圈，再回到最后看到目标的朝向", result.status == "lost"
          and follower._search_near_last_seen.call_count == 2 and result.full_sweeps == 1
          and sum(turns[:12]) == 360.0 and turns[12:] == [30.0])


def check_confirmed_target_ends_sweep() -> None:
    follower = make_follower()
    follower.controls = Mock(enabled=True)
    follower.cfg.settle_s = 0
    target = plate("Kamu", 7)
    follower._match_view = Mock(side_effect=[None, None, target, target])
    found = follower._sweep(time.time() + 3, finish_circle=True)
    check("最后一轮连续辨认出完整昵称后停在当前方向", found is target and follower._full_sweeps == 0
          and [call.args[0] for call in follower.controls.rotate.call_args_list] == [30.0, 30.0])


def check_turn_verifies_exact_name_even_with_new_track() -> None:
    follower = make_follower(target_id=14)
    follower.controls = Mock(enabled=True)
    follower.cfg.settle_s = 0
    old = plate("Kamu", 14, h=28, cx=1542)
    moved = plate("Kamu", 15, h=28, cx=1010)
    modes = []

    def scan(**_kwargs):
        modes.append(follower.live.det_only)
        return None, [old if len(modes) == 1 else moved], []

    follower.live.scan = scan
    follower.stop_check = lambda: follower.controls.tap.called
    try:
        follower.follow(old, time.time() + 1)
    except StopRequested:
        pass
    check("转头后立刻 OCR，用完整昵称接回跳过旧框位置的新轨迹",
          modes[:2] == [False, False] and follower.target_id == 15 and follower.controls.tap.called
          and any("reidentified #14 -> #15" in event for event in follower._moves))

def check_empty_sweep_uses_widest_passage() -> None:
    follower = make_follower()
    follower.controls = Mock(enabled=True)
    follower.cfg.settle_s = 0
    follower.navigator = Mock(ready=True)
    follower.navigator.plan.side_effect = [types.SimpleNamespace(distance=1.5, yaw=0.0),
                                           types.SimpleNamespace(distance=4.0, yaw=30.0), *([None] * 10)]
    target = plate("Kamu", 7)
    follower._match_view = Mock(side_effect=[*([None] * 13), target])
    follower._search_along_road = Mock(return_value=(None, 0.0))
    found = follower.search(time.time() + 3)
    check("首轮扫空后沿开阔通道换位置，并从新位置重新扫视",
          found is target and follower._search_along_road.call_count == 1 and follower._full_sweeps == 1
          and follower.controls.rotate.call_args.args[0] == 60.0
          and any("checking open passage at +60°" in event for event in follower._moves))

def check_crop_preserves_nameplate_coordinates() -> None:
    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    seen_shapes = []

    def detect(image):
        seen_shapes.append(image.shape)
        return [TextBox(np.float32([[81, 50], [131, 50], [131, 60], [81, 60]]), "Kamu", 0.98)]

    engine = types.SimpleNamespace(detect=detect, recognize=lambda _frame, boxes, **_kwargs: boxes)
    capture = types.SimpleNamespace(grab=lambda: frame)
    locator = NameplateLocator({"min_hits": 1})
    live = LiveLocator(engine, locator, capture, scale=0.5)
    _, plates, _ = live.scan(focus=(500, 220))
    check("锁定后缩小检测范围，名字框仍按全屏坐标返回",
          seen_shapes == [(100, 192, 3)] and len(plates) == 1 and plates[0].rect == (470, 220, 100, 20))

def check_opposite_camera_turn_recovers_before_full_sweep() -> None:
    follower = make_follower()
    follower.controls = Mock(spec=OscInputController)
    follower.controls.enabled = True
    follower.controls.estimate_rotation.side_effect = lambda angle: np.copysign(28.5, angle)
    follower.cfg.follow_settle_s = 0
    initial = plate("Kamu", 7, h=51, cx=460)
    centered = plate("Kamu", 9, h=24, cx=960)
    observations = [[initial], [], [centered]]

    def scan(**_kwargs):
        return None, observations.pop(0), []

    follower.live.scan = scan
    follower.stop_check = lambda: any(call.args[0] == "W" for call in follower.controls.sustain_follow_move.call_args_list)
    with patch("src.follower.estimate_camera_yaw", return_value=28.5):
        try:
            follower.follow(initial, time.time() + 2)
        except StopRequested:
            pass
    follow_moves = follower.controls.sustain_follow_move.call_args_list
    check("测到视角反转后立即回看，并恢复对刚确认目标的前进输入",
          follower._turn_polarity == -1 and follower.controls.rotate.call_count == 2
          and follower.controls.rotate.call_args.args[0] == 28.5
          and any(call.args[0] == "W" for call in follow_moves))

def check_follow_distance_hysteresis() -> None:
    follower = make_follower()
    follower.controls = Mock(spec=OscInputController)
    follower.controls.estimate_rotation.return_value = 28.5
    for height in (51.2, 58, 63, 59):
        follower._distance(plate("Kamu", 7, h=height, cx=960), continuous=True)
    movement = [call.args[0] for call in follower.controls.sustain_follow_move.call_args_list]
    check("中距离开始前进，达到更近的阈值才停，阈值附近不会反复启停",
          movement == ["W", "W", None, None])
    follower.mapper = Mock()
    follower.mapper.player_distance.side_effect = [4.0, 2.3, 2.0, 0.95]
    for _ in range(4):
        follower._distance(plate("Kamu", 7, h=75, cx=960), continuous=True)
    movement = [call.args[0] for call in follower.controls.sustain_follow_move.call_args_list]
    check("有可信深度时按实际估算距离前进、停下和避让近身", movement[-4:] == ["W", "W", None, "S"])


def check_single_miss_keeps_forward_input() -> None:
    follower = make_follower()
    follower.controls = Mock(spec=OscInputController)
    follower.controls.enabled = True
    follower.controls.estimate_rotation.return_value = 28.5
    target = plate("Kamu", 7, h=32, cx=960)
    observations = [[target], [], [target], [], []]
    follower.live.scan = lambda **_kwargs: (None, observations.pop(0), [])
    follower.stop_check = lambda: not observations and follower._follow_key is None
    try:
        follower.follow(target, time.time() + 2)
    except StopRequested:
        pass
    check("前进期间漏一帧不松键，连续漏两帧立即停止续走",
          [c.args[0] for c in follower.controls.sustain_follow_move.call_args_list] == ["W", "W", "W", None])



def check_spatial_loss_uses_fresh_ocr() -> None:
    initial = Nameplate((994, 124, 111, 37), "Kamu", .997, track_id=23)
    recovered = Nameplate((1046, 175, 93, 32), "Kamu", .996, track_id=25)
    x, y, w, h = recovered.rect
    read = TextBox(np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32), "Kamu", .996)
    body = TrackedTarget(42, (.4107, .377, .2054, .5794), 2.83, 10., 1)
    new_body = TrackedTarget(49, (.49, .36, .07, .30), 3.4, 13., 1)
    for candidates in ([read], []):
        follower = make_follower()
        follower.spatial_tracking = True
        follower.mapper = Mock()
        follower.mapper.capture_epoch.return_value = 1
        follower.mapper.tracked_target.side_effect = [
            (0., None), (10., body),
            (11., None), (11., None),
            (11., None), (12., None),
            (13., new_body), (13., new_body),
        ]
        follower.live.observe_people = Mock(return_value=np.zeros((1080, 1920, 3), np.uint8))
        follower._scan = Mock(side_effect=[([], []), ([recovered], candidates)])
        follower._follow_motion = Mock()
        follower._distance = Mock()
        follower.cfg.lost_limit = 2
        follower.cfg.lost_grace_s = 0.
        wall_clock = [100.]
        aimed = []

        def aim(target):
            aimed.append(target)
            if len(aimed) == 3:
                wall_clock[0] = 102.
            return 0.

        follower._aim = aim
        with patch("src.follower.time.time", side_effect=lambda: wall_clock[0]), patch("src.follower.time.sleep"):
            result = follower.follow(initial, 101.)
        if candidates:
            check("fresh OCR rescues the missing spatial track and only aims until a body is confirmed again",
                  result.track_id == 25 and aimed[1] is recovered
                  and [call.kwargs["measured_distance"] for call in follower._distance.call_args_list] == [2.83, 3.4]
                  and any("fresh nameplate #25 while person #42 is missing" in move for move in follower._moves))
        else:
            check("cached OCR cannot steer when the spatial target is missing",
                  result.status == "lost" and len(aimed) == 1 and follower._distance.call_count == 1)


def check_stable_relock_renews_search() -> None:
    follower = make_follower()
    follower.controls = Mock(enabled=True)
    follower.cfg.relock_retries = 0
    target = plate("Kamu", 25)
    lost = FollowResult(False, "lost", "Kamu", 1.0, 8, 5)
    restored = FollowResult(False, "lost", "Kamu", 2.0, 15, 10, tracking_restored=True)
    completed = FollowResult(True, "timeout", "Kamu", 10.0, 25, 12)
    follower._match_view = Mock(return_value=target)
    follower.follow = Mock(side_effect=[lost, restored, completed])
    follower._sweep = Mock(return_value=target)
    result = follower.run("Kamu", max_seconds=5)
    check("a new loss after stable recovery can search again, even after the final sweep",
          result is completed and follower._sweep.call_count == 2
          and "search: follow restored, renewed reacquisition attempts" in follower._moves)


def main() -> int:
    check("归一化去装饰符", normalize_name("_ななせ_") == "ななせ")
    check("归一化去空格并小写", normalize_name("Kamu かむ") == "kamuかむ")

    matcher = TargetMatcher("Kamu", 0.7)
    check("完全一致得分 1.0", matcher.score("kamu") == 1.0)
    check("包含关系高分", matcher.score("Kamuかむ。") >= 0.8)
    check("无关名字低于阈值", matcher.score("kanzur") < 0.7)
    check("纯符号不算匹配", matcher.score("___") == 0.0)
    configured = TargetMatcher("蜉蝣_132", aliases=["孵蜡_132"])
    check("仅启用配置的 OCR 别名，不拿数字后缀当身份",
          configured.is_verified("孵蜡_132") and not configured.is_exact("孵蜡_132")
          and configured.score("132") == 0)
    exact = plate("Kamu", track_id=20)
    close_matches = [plate("Kamu1", track_id=21), plate("Kamu2", track_id=22)]
    check("候选分数接近时继续搜索", matcher.match(close_matches) is None)
    check("完整昵称优先于模糊候选", matcher.match([*close_matches, exact]) is exact)

    # 同一画面里既有人名碎片，也有另一个人的"Kamu"
    fragment = plate("かむ", track_id=7, h=37)
    other = plate("Kamu2", track_id=9, h=60)
    plates = [fragment, other]

    follower = make_follower(target_id=None)
    picked, _src = follower._pick_target(plates, 37, (900, 500))
    check("未锁定前按昵称选", picked is other)

    follower = make_follower(target_id=7)
    picked, _src = follower._pick_target(plates, 37, (900, 500))
    check("锁定后轨迹 ID 优先（名字碎片也不丢）", picked is fragment)

    # 锁定后，名字相近但位置跳太远的另一个人不能顶替
    follower = make_follower(target_id=7)
    impostor = plate("Kamu2", track_id=21, h=38, cx=1700, cy=500)
    picked, _src = follower._pick_target([impostor], 37, (900, 500))
    check("锁定后远处相似名不顶替", picked is None)

    # 昵称识别失败时，用框高 + 位置重新接上
    follower = make_follower(target_id=None)
    follower.matcher = TargetMatcher("不存在的名字", 0.9)
    near = plate("???", track_id=11, h=36, cx=920, cy=505)
    far = plate("???", track_id=12, h=36, cx=1800, cy=1000)
    picked, _src = follower._pick_target([far, near], 37, (900, 500))
    check("按框高+位置重接目标", picked is near)

    # 框高差异过大则不认
    wrong_size = plate("???", track_id=13, h=90, cx=910, cy=500)
    picked, _src = follower._pick_target([wrong_size], 37, (900, 500))
    check("框高差异过大不误接", picked is None)

    check_colored_follow()
    check_steering_and_relock()
    check_full_search_fallback()
    check_confirmed_target_ends_sweep()
    check_turn_verifies_exact_name_even_with_new_track()
    check_empty_sweep_uses_widest_passage()
    check_crop_preserves_nameplate_coordinates()
    check_opposite_camera_turn_recovers_before_full_sweep()
    check_follow_distance_hysteresis()
    check_single_miss_keeps_forward_input()
    check_spatial_loss_uses_fresh_ocr()
    check_stable_relock_renews_search()

    ok = all(RESULTS)
    print(f"\n{'全部通过' if ok else '存在失败项'} ({sum(RESULTS)}/{len(RESULTS)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
