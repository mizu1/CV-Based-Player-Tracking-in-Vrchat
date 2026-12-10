"""可视化：在截图副本上画出名字框、ID 与耗时统计（PIL 渲染以支持中日韩文字）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .nameplate import Nameplate
from .ocr_engine import TextBox

_CJK_FONTS = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhl.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
]
_HANGUL_FONTS = [
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/gulim.ttc",
] + _CJK_FONTS

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def _load_font(size: int, hangul: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, hangul)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    for path in (_HANGUL_FONTS if hangul else _CJK_FONTS):
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size)
                _FONT_CACHE[key] = font
                return font
            except OSError:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _has_hangul(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def render(
    frame: np.ndarray,
    plates: list[Nameplate],
    boxes: list[TextBox] | None = None,
    stats: str = "",
    show_text_boxes: bool = False,
) -> np.ndarray:
    canvas = frame.copy()

    if show_text_boxes and boxes:
        for box in boxes:
            pts = box.points.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, (160, 160, 60), 1, cv2.LINE_AA)

    for plate in plates:
        x, y, w, h = (int(round(v)) for v in plate.rect)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (60, 220, 60), 2, cv2.LINE_AA)
        if plate.track_id > 0:
            cv2.circle(canvas, (x + 5, y + 5), 4, (60, 220, 60), -1, cv2.LINE_AA)

    if stats:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (20, 20, 20), -1)
        cv2.putText(canvas, stats, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    if not plates and not (show_text_boxes and boxes) and not stats:
        return canvas

    # 文字标签用 PIL 渲染，保证中文/日文/韩文昵称可读
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for plate in plates:
        x, y, w, h = plate.rect
        label = f"#{plate.track_id} {plate.text} {plate.score:.2f}"
        font = _load_font(16, _has_hangul(plate.text))
        ty = max(0.0, y - 20)
        label_w = draw.textlength(label, font=font)
        draw.rectangle([x, ty, x + label_w + 8, ty + 19], fill=(20, 90, 20))
        draw.text((x + 3, ty + 1), label, font=font, fill=(235, 255, 235))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
