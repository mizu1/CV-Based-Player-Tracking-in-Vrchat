"""OCR Based Player Tracking in VRChat."""

from .capture import Region, ScreenCapture, find_window_region, list_windows
from .nameplate import Nameplate, NameplateLocator
from .ocr_engine import OCREngine, TextBox

__all__ = [
    "Region",
    "ScreenCapture",
    "find_window_region",
    "list_windows",
    "Nameplate",
    "NameplateLocator",
    "OCREngine",
    "TextBox",
]
