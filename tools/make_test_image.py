"""生成一张模拟 VRChat 场景的测试图，用于验证 OCR 名字框定位。

VRChat 名字板特点：
  * 只有文字 + 黑色描边，没有底色板
  * 白色（或浅色）字体，随距离缩放
  * 可能包含中文 / 英文 / 日文 / 韩文 / 俄文昵称
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

FONT_CANDIDATES = {
    "latin": ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"],
    "ch": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"],
    "japan": ["C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc"],
    "korean": ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/gulim.ttc"],
}

# 昵称 + 位置 + 字号（相对 1080p）
NAMEPLATES = [
    ("Kirito_88", 0.10, 0.18, 30, "latin"),
    ("夜桜みなと", 0.55, 0.12, 32, "japan"),
    ("猫咪不吃鱼", 0.30, 0.42, 34, "ch"),
    ("하늘색고양이", 0.68, 0.52, 30, "korean"),
    ("Dmitry Volkov", 0.15, 0.72, 26, "latin"),
    ("Astro_Fox", 0.62, 0.80, 22, "latin"),
]


def make_background(w: int, h: int) -> np.ndarray:
    """构造带噪点、色块的暗色场景背景（模拟 3D 世界）。"""
    rng = np.random.default_rng(7)
    base = np.zeros((h, w, 3), np.uint8)
    top = np.array([52, 38, 28], np.float32)
    bottom = np.array([18, 16, 22], np.float32)
    ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    base[:] = (top * (1 - ramp) + bottom * ramp).astype(np.uint8)

    for _ in range(40):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        radius = int(rng.integers(40, 260))
        color = tuple(int(c) for c in rng.integers(30, 200, size=3))
        cv2.circle(base, center, radius, color, -1, lineType=cv2.LINE_AA)

    for _ in range(25):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (p1[0] + int(rng.integers(80, 500)), p1[1] + int(rng.integers(-200, 200)))
        color = tuple(int(c) for c in rng.integers(20, 150, size=3))
        cv2.line(base, p1, p2, color, int(rng.integers(3, 18)), cv2.LINE_AA)

    noise = rng.normal(0, 9, size=(h, w, 3))
    base = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(base, (0, 0), 1.2)


def load_font(kind: str, size: int):
    from PIL import ImageFont

    for path in FONT_CANDIDATES[kind] + FONT_CANDIDATES["latin"]:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_nameplate(img: np.ndarray, text: str, cx: int, cy: int, size: int, kind: str) -> None:
    """绘制带黑色描边的白色名字，位置为文本框中心。"""
    from PIL import Image, ImageDraw

    font = load_font(kind, size)
    probe = Image.new("RGB", (10, 10))
    left, top, right, bottom = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    tw, th = right - left, bottom - top

    layer = Image.new("RGBA", (tw + size * 2, th + size * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    origin = (size - left, size - top)
    # 先画粗描边，再画白色文字（VRChat 名字板的效果）
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            if dx * dx + dy * dy > 11:
                continue
            draw.text((origin[0] + dx, origin[1] + dy), text, font=font, fill=(0, 0, 0, 255))
    draw.text(origin, text, font=font, fill=(245, 245, 245, 255))

    patch = np.array(layer)
    x0 = int(cx - patch.shape[1] / 2)
    y0 = int(cy - patch.shape[0] / 2)
    x0 = max(0, min(img.shape[1] - patch.shape[1], x0))
    y0 = max(0, min(img.shape[0] - patch.shape[0], y0))
    roi = img[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = (patch[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1 - alpha)).astype(np.uint8)


def build(width: int = 1920, height: int = 1080) -> np.ndarray:
    img = make_background(width, height)
    for text, fx, fy, size, kind in NAMEPLATES:
        draw_nameplate(img, text, int(width * fx), int(height * fy), size, kind)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="生成模拟 VRChat 名字板测试图")
    parser.add_argument("--out", default="assets/test_scene.png")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    img = build(args.width, args.height)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"已保存测试图: {out.resolve()}  ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
