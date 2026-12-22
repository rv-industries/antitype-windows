"""Native macOS DesktopController via Quartz CGEvent, AppKit, and screencapture."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import AppKit
import ApplicationServices
import Quartz

logger = logging.getLogger(__name__)


from .errors import DesktopHaltedError, BlockedAppError


# macOS US virtual keycodes for common keys
_KEYCODES: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
    "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
    "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
    "backspace": 51, "delete": 51, "escape": 53, "esc": 53,
    "f5": 96, "f6": 97, "f7": 98, "f3": 99, "f8": 100, "f9": 101, "f11": 103,
    "f10": 109, "f12": 111, "home": 115, "page_up": 116, "pageup": 116,
    "forward_delete": 117, "f4": 118, "end": 119, "f2": 120,
    "page_down": 121, "pagedown": 121, "f1": 122,
    "left": 123, "right": 124, "down": 125, "up": 126,
}

_MODIFIER_FLAGS: dict[str, int] = {
    "cmd": Quartz.kCGEventFlagMaskCommand,
    "command": Quartz.kCGEventFlagMaskCommand,
    "super": Quartz.kCGEventFlagMaskCommand,
    "super_l": Quartz.kCGEventFlagMaskCommand,
    "super_r": Quartz.kCGEventFlagMaskCommand,
    "meta": Quartz.kCGEventFlagMaskCommand,
    "meta_l": Quartz.kCGEventFlagMaskCommand,
    "meta_r": Quartz.kCGEventFlagMaskCommand,
    "ctrl": Quartz.kCGEventFlagMaskControl,
    "control": Quartz.kCGEventFlagMaskControl,
    "control_l": Quartz.kCGEventFlagMaskControl,
    "control_r": Quartz.kCGEventFlagMaskControl,
    "alt": Quartz.kCGEventFlagMaskAlternate,
    "alt_l": Quartz.kCGEventFlagMaskAlternate,
    "alt_r": Quartz.kCGEventFlagMaskAlternate,
    "option": Quartz.kCGEventFlagMaskAlternate,
    "shift": Quartz.kCGEventFlagMaskShift,
    "shift_l": Quartz.kCGEventFlagMaskShift,
    "shift_r": Quartz.kCGEventFlagMaskShift,
}


class MacDesktopController:
    """Drives the host macOS desktop directly with Retina coordinate normalization and safety guards."""

    def __init__(
        self,
        *,
        blocked_apps: list[str] | None = None,
        max_width: int = 1280,
        smooth_cursor: bool = True,
    ) -> None:
        self._blocked_apps = {a.strip().lower() for a in (blocked_apps or []) if a.strip()}
        self._max_width = max_width
        self._smooth_cursor = smooth_cursor
        self._halted = threading.Event()
        self._screenshot_lock = threading.Lock()
        self._last_screenshot_bytes: bytes | None = None
        self._last_screenshot_ts: float = 0.0
        self._last_screenshot_app: str = ""
        self._event_source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)

        self._screen_w = 1440.0
        self._screen_h = 900.0
        self._backing_scale = 2.0
        self._refresh_screen_metrics()

        # Initialized to logical size (scaled down to max_width); updated on every screenshot
        if self._screen_w > self._max_width:
            ratio = self._max_width / self._screen_w
            self._cap_w = int(round(self._screen_w * ratio))
            self._cap_h = int(round(self._screen_h * ratio))
        else:
            self._cap_w = int(round(self._screen_w))
            self._cap_h = int(round(self._screen_h))

    def _refresh_screen_metrics(self) -> None:
        did = Quartz.CGMainDisplayID()
        bounds = Quartz.CGDisplayBounds(did)
        w = float(bounds.size.width)
        h = float(bounds.size.height)
        if w <= 0.0 or h <= 0.0:
            return
        self._screen_w = w
        self._screen_h = h
        mode = Quartz.CGDisplayCopyDisplayMode(did)
        if mode is not None:
            pw = float(Quartz.CGDisplayModeGetPixelWidth(mode))
            if pw > 0.0:
                self._backing_scale = pw / w

    @staticmethod
    def permission_status() -> dict[str, bool]:
        return {
            "accessibility": bool(ApplicationServices.AXIsProcessTrusted()),
            "screen_recording": bool(Quartz.CGPreflightScreenCaptureAccess()),
            "input_monitoring": bool(Quartz.CGPreflightListenEventAccess()),
        }

    @property
    def is_halted(self) -> bool:
        return self._halted.is_set()

    @property
    def display_size(self) -> tuple[int, int]:
        return (self._cap_w, self._cap_h)

    @property
    def backing_scale(self) -> float:
        return self._backing_scale

    def halt(self) -> None:
        self._halted.set()

    def active_app(self) -> str:
        app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        return str(app.localizedName()) if app is not None else ""

    def _guard(self) -> str:
        if self._halted.is_set():
            raise DesktopHaltedError("Desktop input halted by emergency kill-switch.")
        front = self.active_app()
        if front.strip().lower() in self._blocked_apps:
            raise BlockedAppError(
                f"Blocked app {front!r} is frontmost; refusing desktop input."
            )
        return front

    def _to_logical(self, x: int, y: int) -> tuple[float, float]:
        lx = max(0.0, min(self._screen_w - 1.0, float(x) * self._screen_w / max(1, self._cap_w)))
        ly = max(0.0, min(self._screen_h - 1.0, float(y) * self._screen_h / max(1, self._cap_h)))
        return (lx, ly)

    def screenshot(self) -> tuple[bytes, float]:
        with self._screenshot_lock:
            front = self._guard()
            self._refresh_screen_metrics()
            with tempfile.TemporaryDirectory(prefix="antitype_cap_") as tmpdir:
                out_path = Path(tmpdir) / "screen.bmp"
                proc = subprocess.run(
                    ["/usr/sbin/screencapture", "-x", "-C", "-D", "1", "-t", "bmp", str(out_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0 or not out_path.is_file():
                    raise RuntimeError(
                        f"screencapture failed (rc={proc.returncode}): {proc.stderr.strip()}. "
                        "Grant Screen Recording permission in System Settings -> Privacy & Security."
                    )

                # Downscale in memory via CoreGraphics + single JPEG encode (avoids 2 sips forks & double-JPEG artifacts)
                url = AppKit.NSURL.fileURLWithPath_(str(out_path))
                src = Quartz.CGImageSourceCreateWithURL(url, None)
                if src is None:
                    raise RuntimeError("Failed to decode captured screenshot via CGImageSource.")
                thumb = Quartz.CGImageSourceCreateThumbnailAtIndex(
                    src,
                    0,
                    {
                        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
                        Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
                        Quartz.kCGImageSourceThumbnailMaxPixelSize: self._max_width,
                    },
                )
                if thumb is None:
                    raise RuntimeError("Failed to downscale captured screenshot via CoreGraphics.")
                self._cap_w = int(Quartz.CGImageGetWidth(thumb))
                self._cap_h = int(Quartz.CGImageGetHeight(thumb))
                rep = AppKit.NSBitmapImageRep.alloc().initWithCGImage_(thumb)
                jpg = rep.representationUsingType_properties_(
                    AppKit.NSBitmapImageFileTypeJPEG,
                    {AppKit.NSImageCompressionFactor: 0.85},
                )
                data = bytes(jpg)
                self._last_screenshot_bytes = data
                self._last_screenshot_ts = time.monotonic()
                self._last_screenshot_app = front
                return (data, self._backing_scale)

    def latest_screenshot(self, *, max_age_sec: float = 2.0) -> tuple[bytes, str]:
        """Return a recent cached screenshot (if still fresh and safe) or capture a new one."""
        front = self._guard()
        with self._screenshot_lock:
            if (
                self._last_screenshot_bytes is not None
                and (time.monotonic() - self._last_screenshot_ts) <= max_age_sec
                and self._last_screenshot_app == front
            ):
                return (self._last_screenshot_bytes, front)
        data, _scale = self.screenshot()
        return (data, self._last_screenshot_app or front)

    def _cursor_logical(self) -> tuple[float, float]:
        pt = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(pt.x), float(pt.y))

    def cursor_position(self) -> tuple[int, int]:
        lx, ly = self._cursor_logical()
        cx = int(round(lx * self._cap_w / max(1.0, self._screen_w)))
        cy = int(round(ly * self._cap_h / max(1.0, self._screen_h)))
        return (cx, cy)

    def screenshot_crop(self, x0: int, y0: int, x1: int, y1: int) -> bytes:
        self._guard()
        with self._screenshot_lock:
            raw = self._last_screenshot_bytes
        if raw is None:
            raw, _scale = self.screenshot()
        ns_data = AppKit.NSData.dataWithBytes_length_(raw, len(raw))
        src = Quartz.CGImageSourceCreateWithData(ns_data, None)
        cg_img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None) if src is not None else None
        if cg_img is None:
            raise RuntimeError("Failed to decode cached screenshot for zoom crop.")
        img_w = Quartz.CGImageGetWidth(cg_img)
        img_h = Quartz.CGImageGetHeight(cg_img)
        rx0 = max(0, min(img_w - 1, int(x0)))
        ry0 = max(0, min(img_h - 1, int(y0)))
        rx1 = max(rx0 + 1, min(img_w, int(x1)))
        ry1 = max(ry0 + 1, min(img_h, int(y1)))
        rect = Quartz.CGRectMake(rx0, ry0, rx1 - rx0, ry1 - ry0)
        cropped = Quartz.CGImageCreateWithImageInRect(cg_img, rect)
        if cropped is None:
            raise RuntimeError(f"Failed to crop screenshot region ({rx0},{ry0})-({rx1},{ry1}).")
        rep = AppKit.NSBitmapImageRep.alloc().initWithCGImage_(cropped)
        jpg = rep.representationUsingType_properties_(
            AppKit.NSBitmapImageFileTypeJPEG, {AppKit.NSImageCompressionFactor: 0.85}
        )
        return bytes(jpg)

    def _glide_logical(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        event_type: int,
        arc: bool = False,
        min_duration: float = 0.08,
        max_duration: float = 0.38,
    ) -> None:
        x0, y0 = start
        x1, y1 = end
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)

        if not self._smooth_cursor or dist < 3.0:
            ev = Quartz.CGEventCreateMouseEvent(
                self._event_source, event_type, end, Quartz.kCGMouseButtonLeft
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            return

        duration = min(max_duration, max(min_duration, min_duration + dist / 3500.0))
        steps = max(6, int(round(duration * 75.0)))
        dt = duration / steps

        # Subtle quadratic Bézier bow for human-looking cursor travel (disabled during drags)
        if arc and dist >= 80.0:
            bow = min(16.0, dist * 0.03)
            nx = -dy / dist
            ny = dx / dist
            cx = (x0 + x1) * 0.5 + nx * bow
            cy = (y0 + y1) * 0.5 + ny * bow
        else:
            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5

        t_start = time.perf_counter()
        for i in range(1, steps + 1):
            if self._halted.is_set():
                raise DesktopHaltedError("Desktop input halted by emergency kill-switch.")
            t = i / steps
            # Quintic smootherstep ease-in-out
            u = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
            inv = 1.0 - u
            px = inv * inv * x0 + 2.0 * inv * u * cx + u * u * x1
            py = inv * inv * y0 + 2.0 * inv * u * cy + u * u * y1
            px = max(0.0, min(self._screen_w - 1.0, px))
            py = max(0.0, min(self._screen_h - 1.0, py))
            ev = Quartz.CGEventCreateMouseEvent(
                self._event_source, event_type, (px, py), Quartz.kCGMouseButtonLeft
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            target_t = t_start + i * dt
            remaining = target_t - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)

    def move(self, x: int, y: int) -> None:
        self._guard()
        start = self._cursor_logical()
        pt = self._to_logical(x, y)
        self._glide_logical(
            start,
            pt,
            event_type=Quartz.kCGEventMouseMoved,
            arc=True,
        )

    def mouse_down(self, x: int | None = None, y: int | None = None) -> None:
        self._guard()
        if x is None or y is None:
            x, y = self.cursor_position()
        else:
            self.move(x, y)
        pt = self._to_logical(x, y)
        ev = Quartz.CGEventCreateMouseEvent(
            self._event_source, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def mouse_up(self, x: int | None = None, y: int | None = None) -> None:
        self._guard()
        if x is None or y is None:
            x, y = self.cursor_position()
        pt = self._to_logical(x, y)
        ev = Quartz.CGEventCreateMouseEvent(
            self._event_source, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def click(
        self,
        x: int | None = None,
        y: int | None = None,
        *,
        button: str = "left",
        double: bool = False,
        clicks: int = 1,
    ) -> None:
        self._guard()
        if x is None or y is None:
            x, y = self.cursor_position()
        pt = self._to_logical(x, y)
        btn = button.lower()
        if btn == "right":
            down_t, up_t, cg_btn = (
                Quartz.kCGEventRightMouseDown,
                Quartz.kCGEventRightMouseUp,
                Quartz.kCGMouseButtonRight,
            )
        elif btn == "middle":
            down_t, up_t, cg_btn = (
                Quartz.kCGEventOtherMouseDown,
                Quartz.kCGEventOtherMouseUp,
                Quartz.kCGMouseButtonCenter,
            )
        else:
            down_t, up_t, cg_btn = (
                Quartz.kCGEventLeftMouseDown,
                Quartz.kCGEventLeftMouseUp,
                Quartz.kCGMouseButtonLeft,
            )

        self.move(x, y)
        time.sleep(0.03)
        count = 2 if double else max(1, clicks)
        for i in range(1, count + 1):
            self._guard()
            ev_down = Quartz.CGEventCreateMouseEvent(self._event_source, down_t, pt, cg_btn)
            ev_up = Quartz.CGEventCreateMouseEvent(self._event_source, up_t, pt, cg_btn)
            if count > 1:
                Quartz.CGEventSetIntegerValueField(ev_down, Quartz.kCGMouseEventClickState, i)
                Quartz.CGEventSetIntegerValueField(ev_up, Quartz.kCGMouseEventClickState, i)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
            time.sleep(0.015)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
            if i < count:
                time.sleep(0.03)

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self._guard()
        p1 = self._to_logical(x1, y1)
        p2 = self._to_logical(x2, y2)
        self.move(x1, y1)
        time.sleep(0.03)
        ev_down = Quartz.CGEventCreateMouseEvent(
            self._event_source, Quartz.kCGEventLeftMouseDown, p1, Quartz.kCGMouseButtonLeft
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        time.sleep(0.03)
        self._glide_logical(
            p1,
            p2,
            event_type=Quartz.kCGEventLeftMouseDragged,
            arc=False,
            min_duration=0.14,
            max_duration=0.45,
        )
        time.sleep(0.03)
        self._guard()
        ev_up = Quartz.CGEventCreateMouseEvent(
            self._event_source, Quartz.kCGEventLeftMouseUp, p2, Quartz.kCGMouseButtonLeft
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)

    def type_text(self, text: str) -> None:
        """Type Unicode text layout-independently (works on German QWERTZ, US QWERTY, umlauts)."""
        self._guard()
        for idx, ch in enumerate(text):
            if self._halted.is_set():
                raise DesktopHaltedError("Desktop input halted by emergency kill-switch.")
            if idx > 0 and idx % 16 == 0:
                self._guard()
            if ch == "\n":
                self.hotkey(["return"])
                continue
            if ch == "\t":
                self.hotkey(["tab"])
                continue
            ev_down = Quartz.CGEventCreateKeyboardEvent(self._event_source, 0, True)
            ev_up = Quartz.CGEventCreateKeyboardEvent(self._event_source, 0, False)
            Quartz.CGEventSetFlags(ev_down, 0)
            Quartz.CGEventSetFlags(ev_up, 0)
            Quartz.CGEventKeyboardSetUnicodeString(ev_down, len(ch), ch)
            Quartz.CGEventKeyboardSetUnicodeString(ev_up, len(ch), ch)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
            time.sleep(0.003)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
            time.sleep(0.005)

    def _resolve_hotkey(self, keys: list[str]) -> tuple[int, str | None, int | None]:
        flags = 0
        key_name: str | None = None
        for raw in keys:
            k = raw.strip().lower()
            if k in _MODIFIER_FLAGS:
                flags |= _MODIFIER_FLAGS[k]
            else:
                key_name = k
        if key_name is None:
            return (flags, None, None)
        return (flags, key_name, _KEYCODES.get(key_name))

    def hotkey(self, keys: list[str]) -> None:
        self._guard()
        flags, key_name, keycode = self._resolve_hotkey(keys)
        if key_name is None:
            return
        if keycode is None:
            if len(key_name) == 1:
                self.type_text(key_name)
                return
            raise ValueError(f"Unsupported key name: {key_name!r}")

        ev_down = Quartz.CGEventCreateKeyboardEvent(self._event_source, keycode, True)
        ev_up = Quartz.CGEventCreateKeyboardEvent(self._event_source, keycode, False)
        Quartz.CGEventSetFlags(ev_down, flags)
        Quartz.CGEventSetFlags(ev_up, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        time.sleep(0.025)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
        time.sleep(0.10 if (flags & Quartz.kCGEventFlagMaskCommand) else 0.04)

    def hold_key(self, keys: list[str], duration: float) -> None:
        """Hold a key combination down for `duration` seconds, checking kill-switch continuously."""
        self._guard()
        flags, key_name, keycode = self._resolve_hotkey(keys)
        if key_name is None or keycode is None:
            return
        ev_down = Quartz.CGEventCreateKeyboardEvent(self._event_source, keycode, True)
        ev_up = Quartz.CGEventCreateKeyboardEvent(self._event_source, keycode, False)
        Quartz.CGEventSetFlags(ev_down, flags)
        Quartz.CGEventSetFlags(ev_up, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        try:
            deadline = time.perf_counter() + min(5.0, max(0.05, duration))
            while time.perf_counter() < deadline:
                if self._halted.is_set():
                    raise DesktopHaltedError("Desktop input halted by emergency kill-switch.")
                time.sleep(min(0.05, max(0.0, deadline - time.perf_counter())))
        finally:
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)

    def scroll(
        self, x: int | None = None, y: int | None = None, dx: int = 0, dy: int = 0
    ) -> None:
        self._guard()
        if x is not None and y is not None:
            self.move(x, y)
            time.sleep(0.02)
        ev = Quartz.CGEventCreateScrollWheelEvent(
            self._event_source, Quartz.kCGScrollEventUnitLine, 2, int(dy), int(dx)
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
