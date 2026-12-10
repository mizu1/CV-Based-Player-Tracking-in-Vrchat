"""过滤层自测（不依赖 OCR 模型，直接用构造的文本框 + 合成画面验证判定逻辑）。

运行：python tests/test_filters.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.filters import estimate_camera_yaw  # noqa: E402
from src.nameplate import NameplateLocator  # noqa: E402
from src.ocr_engine import TextBox  # noqa: E402

CFG = {
    "min_height": 10,
    "min_aspect": 1.15,
    "min_score": 0.5,
    "min_text_like": 0.7,
    "min_hits": 2,
    "min_text_len": 2,
    "drop_text_patterns": ["^[A-Z]$", "^F\\d{1,2}$", "^(Esc|Tab)$"],
    "exclude_zones": [[0.0, 0.0, 0.13, 0.17], [0.92, 0.0, 1.0, 0.22]],
    "static_ui": {"enabled": True, "still_px": 2.5, "still_frames": 4, "motion_threshold": 1.2},
    "color": {"enabled": True, "max_sat_ratio": 0.45, "min_glyph_value": 45},
    "background_locked": {"enabled": True, "min_motion": 4.0, "tolerance": 2.5, "frames": 3},
    "tracking": {"iou_thresh": 0.2, "max_age": 12},
}

RESULTS: list[bool] = []


def check(name: str, ok: bool) -> None:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def rect_box(x, y, w, h, text, score=0.99) -> TextBox:
    pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
    return TextBox(pts, text, score)


def make_scene(seed: int = 0) -> np.ndarray:
    """合成一张"有纹理但无彩色"的底图：LK 能跟踪，颜色过滤不会误杀。"""
    rng = np.random.default_rng(seed)
    img = np.full((1080, 1920, 3), 22, np.uint8)
    for _ in range(160):
        x, y = int(rng.integers(0, 1880)), int(rng.integers(0, 1040))
        w, h = int(rng.integers(24, 140)), int(rng.integers(24, 140))
        v = int(rng.integers(55, 120))
        cv2.rectangle(img, (x, y), (x + w, y + h), (v, v, v), -1)
    return img


def shift(img: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]))


def main() -> int:
    base = make_scene()

    # 1) HUD 固定区域：角落丢弃，中央保留
    loc = NameplateLocator(CFG)
    loc.set_frame(base)
    hud = rect_box(30, 110, 45, 30, "Tab")
    center = rect_box(900, 500, 150, 40, "haru_1206")
    kept = loc.geometry_filter([hud, center])
    check("HUD 区域被剔除", len(kept) == 1 and kept[0].text == "haru_1206")

    # 2) 文本规则
    check(
        "文本规则",
        loc.gate.reject_text("R") and loc.gate.reject_text("Esc") and not loc.gate.reject_text("jank1104"),
    )

    # 3) 彩色字形 = 场景贴图；灰白字形保留
    colorful = np.zeros((200, 600, 3), np.uint8)
    colorful[40:90, 40:240] = (255, 0, 255)
    colorful[120:170, 40:240] = (235, 235, 235)
    check("彩色字形被过滤", loc.gate.reject_color(colorful, (40, 40, 200, 50)))
    check("灰白字形保留", not loc.gate.reject_color(colorful, (40, 120, 200, 50)))

    # 4) 相机移动：屏幕锚定的 HUD 被剔除，有视差的玩家名保留
    loc_moving = NameplateLocator(CFG)
    last = []
    for i in range(1, 9):
        frame = shift(base, i * 12)
        loc_moving.set_frame(frame)
        hud_box = rect_box(700, 300, 60, 26, "HUDX")  # 恒定屏幕位置
        player_box = rect_box(300 + i * 19, 600, 150, 40, "haru_1206")  # 位移 1.6 倍
        last = loc_moving.finalize([hud_box, player_box], frame)
    texts = {p.text for p in last}
    check("相机移动时剔除静止 HUD", "HUDX" not in texts)
    check("有视差的玩家名保留（HUD 场景）", "haru_1206" in texts)

    # 5) 相机移动：跟随背景精确移动的招牌被剔除
    loc_bg = NameplateLocator(CFG)
    last_bg = []
    for i in range(1, 9):
        frame = shift(base, i * 8)
        loc_bg.set_frame(frame)
        sign = rect_box(700 + i * 8, 300, 60, 26, "SIGNX")  # 与背景位移一致
        player = rect_box(300 + i * 14, 600, 150, 40, "haru_1206")  # 1.75 倍
        last_bg = loc_bg.finalize([sign, player], frame)
    texts_bg = {p.text for p in last_bg}
    check("背景位移被正确估计", loc_bg.gate.flow.motion >= 4.0)
    check("跟随背景的招牌被剔除", "SIGNX" not in texts_bg)
    check("有视差的玩家名保留（招牌场景）", "haru_1206" in texts_bg)

    # 5.5) 速度预测匹配：中间漏检两帧、且框在移动，仍应续上同一 ID
    import time as _time

    cfg_track = dict(CFG)
    cfg_track["min_hits"] = 1
    loc_track = NameplateLocator(cfg_track)
    seen: list[tuple[int, int]] = []
    for i in range(9):
        loc_track.set_frame(base)
        boxes = [] if i in (4, 5) else [rect_box(300 + i * 45, 600, 120, 34, "haru_1206")]
        plates = loc_track.finalize(boxes, base)
        if plates:
            seen.append((i, plates[0].track_id))
        _time.sleep(0.01)
    ids = {tid for _, tid in seen}
    check(f"漏检两帧后 ID 保持（帧数 {len(seen)}/7）", len(ids) == 1 and len(seen) == 7)

    # 6) 相机静止：不做运动类剔除（避免误杀站桩玩家）
    loc_static = NameplateLocator(CFG)
    last_static = []
    for _ in range(8):
        loc_static.set_frame(base)
        last_static = loc_static.finalize([rect_box(700, 300, 60, 26, "HUDX")], base)
    check("相机静止时保留静止文本", any(p.text == "HUDX" for p in last_static))
    check("相机静止时运动量接近 0", loc_static.gate.motion < 0.5)

    focal = base.shape[1] / 2
    camera = np.array([[focal, 0, focal], [0, focal, base.shape[0] / 2], [0, 0, 1.0]])
    for expected in (-28.5, 28.5):
        rotation = cv2.Rodrigues(np.array([0.0, np.deg2rad(-expected), 0.0]))[0]
        turned = cv2.warpPerspective(base, camera @ rotation @ np.linalg.inv(camera), base.shape[1::-1])
        measured = estimate_camera_yaw(base, turned, 90)
        check(f"从重叠场景估计 {expected:+.1f}° 的实际转向", measured is not None and abs(measured - expected) < 2.0)
    check("无纹理画面无法确认转向", estimate_camera_yaw(np.zeros_like(base), base, 90) is None)

    ok = all(RESULTS)
    print(f"\n{'全部通过' if ok else '存在失败项'} ({sum(RESULTS)}/{len(RESULTS)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
