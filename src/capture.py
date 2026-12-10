"""屏幕 / 游戏窗口捕获（mss + Win32）。"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import numpy as np

try:  # 让 Win32 返回物理像素坐标，避免高 DPI 缩放下截图区域错位
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


@dataclass
class Region:
    left: int
    top: int
    width: int
    height: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.width, self.height

    def scaled(self, factor: float) -> "Region":
        return Region(
            int(self.left * factor), int(self.top * factor),
            int(self.width * factor), int(self.height * factor),
        )

    def to_dict(self) -> dict:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def list_windows(keyword: str = "") -> list[tuple[int, str]]:
    """列出可见窗口 (hwnd, title)，用于查找 VRChat 窗口。"""
    import win32gui

    found: list[tuple[int, str]] = []

    def _enum(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return True
        if keyword.lower() in title.lower():
            found.append((hwnd, title))
        return True

    win32gui.EnumWindows(_enum, None)
    return found


def _window_handles(title_substr: str) -> list[int]:
    return [hwnd for hwnd, _title in list_windows(title_substr)]


def is_foreground(title_substr: str) -> bool:
    """目标窗口是否是当前前台窗口（截屏只认屏幕最上层，失焦就会抓到别的窗口）。"""
    try:
        import win32gui
    except ImportError:
        return True
    fg = win32gui.GetForegroundWindow()
    if not fg:
        return False
    title = win32gui.GetWindowText(fg)
    return title_substr.lower() in title.lower()


def bring_to_front(title_substr: str = "VRChat") -> bool:
    """把目标窗口切到前台。失败返回 False（Windows 对抢焦点有限制）。"""
    try:
        import win32con
        import win32gui
    except ImportError:
        return False
    if is_foreground(title_substr):
        return True
    for hwnd in _window_handles(title_substr):
        try:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
            time.sleep(0.2)
            if is_foreground(title_substr):
                return True
        except Exception:
            continue
    return False


def find_window_region(title_substr: str = "VRChat") -> Region | None:
    """按窗口标题子串查找客户区在屏幕上的位置（物理像素）。"""
    import win32gui

    candidates = list_windows(title_substr)
    if not candidates:
        return None
    # 优先选择面积最大的窗口（避免匹配到启动器 / 日志窗口）
    best: Region | None = None
    for hwnd, _title in candidates:
        if win32gui.IsIconic(hwnd):
            continue
        _l, _t, right, bottom = win32gui.GetClientRect(hwnd)
        if right <= 0 or bottom <= 0:
            continue
        left, top = win32gui.ClientToScreen(hwnd, (0, 0))
        region = Region(left, top, right, bottom)
        if best is None or region.width * region.height > best.width * best.height:
            best = region
    return best


class ScreenCapture:
    """按固定区域或跟随窗口截屏。grab() 返回 BGR ndarray。"""

    def __init__(
        self,
        region: Region | None = None,
        monitor: int = 1,
        window_title: str | None = None,
        max_fps: float = 0.0,
    ) -> None:
        import mss

        self._mss = mss.mss()
        self._region = region
        self._window_title = window_title
        self._min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
        self._last_grab = 0.0

        if region is None:
            if window_title:
                found = find_window_region(window_title)
                if found is None:
                    raise RuntimeError(f"未找到标题包含 {window_title!r} 的窗口，请改用 --region 或 --monitor")
                self._region = found
            else:
                monitors = self._mss.monitors
                if monitor >= len(monitors):
                    raise RuntimeError(f"显示器 {monitor} 不存在，可用: 0..{len(monitors) - 1}")
                m = monitors[monitor]
                self._region = Region(m["left"], m["top"], m["width"], m["height"])

    @property
    def region(self) -> Region:
        assert self._region is not None
        return self._region

    @property
    def window_title(self) -> str | None:
        return self._window_title

    def refresh_window_region(self) -> Region | None:
        if not self._window_title:
            return self._region
        found = find_window_region(self._window_title)
        if found is not None:
            self._region = found
        return self._region

    def grab(self, refresh: bool = True) -> np.ndarray:
        if self._min_interval > 0:
            wait = self._min_interval - (time.perf_counter() - self._last_grab)
            if wait > 0:
                time.sleep(wait)
        if refresh and self._window_title:
            self.refresh_window_region()
        region = self.region
        shot = self._mss.grab(
            {"left": region.left, "top": region.top, "width": region.width, "height": region.height}
        )
        self._last_grab = time.perf_counter()
        frame = np.asarray(shot, dtype=np.uint8)  # BGRA
        return frame[:, :, :3]

    def close(self) -> None:
        try:
            self._mss.close()
        except Exception:
            pass

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
