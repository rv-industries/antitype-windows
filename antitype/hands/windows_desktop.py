"""Windows desktop adapter. OS imports are deferred for headless unit tests."""
from __future__ import annotations

import io
import threading
import time

from .errors import BlockedAppError, DesktopHaltedError


class NativeWindowsBackend:
    def __init__(self):
        import ctypes
        import win32gui
        import win32process
        import psutil
        from pynput import keyboard, mouse

        # Physical pixels throughout, including on scaled Windows displays.
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        self.gui, self.process, self.psutil = win32gui, win32process, psutil
        self.keyboard, self.mouse = keyboard.Controller(), mouse.Controller()
        self.Key, self.Button = keyboard.Key, mouse.Button

    def _app(self, hwnd):
        if not hwnd:
            raise RuntimeError("No interactive foreground window")
        _, pid = self.process.GetWindowThreadProcessId(hwnd)
        return self.psutil.Process(pid).name()

    def active_app(self):
        return self._app(self.gui.GetForegroundWindow())

    def visible_apps(self):
        names = []
        def visit(hwnd, _):
            if self.gui.IsWindowVisible(hwnd) and self.gui.GetWindowText(hwnd):
                names.append(self._app(hwnd))
        self.gui.EnumWindows(visit, None)
        return names

    @staticmethod
    def _primary(capture):
        # The Windows primary display owns the virtual-desktop origin. Do not
        # rely on enumeration order in mixed/multiple-monitor configurations.
        return next(m for m in capture.monitors[1:] if m["left"] == 0 and m["top"] == 0)

    def size(self):
        import mss
        with mss.mss() as capture:
            monitor = self._primary(capture)
            return monitor["width"], monitor["height"]

    def capture(self):
        import mss
        from PIL import Image
        with mss.mss() as capture:
            frame = capture.grab(self._primary(capture))
            return Image.frombytes("RGB", frame.size, frame.rgb)

    def position(self):
        return self.mouse.position

    def move(self, x, y):
        self.mouse.position = (x, y)

    def button(self, name, pressed):
        method = self.mouse.press if pressed else self.mouse.release
        method(getattr(self.Button, name))

    def scroll(self, dx, dy):
        self.mouse.scroll(dx, dy)

    def key(self, key, pressed):
        aliases = {"return": "enter", "escape": "esc", "backspace": "backspace",
                   "pageup": "page_up", "pagedown": "page_down",
                   "super": "cmd", "command": "cmd", "meta": "cmd",
                    "control": "ctrl", "control_l": "ctrl_l", "control_r": "ctrl_r",
                   "super_l": "cmd_l", "super_r": "cmd_r",
                   "meta_l": "cmd_l", "meta_r": "cmd_r",
                   "option": "alt", "forward_delete": "delete"}
        key = aliases.get(key, key)
        resolved = getattr(self.Key, key, None)
        if resolved is None:
            if len(key) != 1:
                raise ValueError(f"Unsupported key: {key}")
            resolved = key
        (self.keyboard.press if pressed else self.keyboard.release)(resolved)


class WindowsDesktopController:
    """Primary-monitor control; blocked visible windows veto capture entirely.

    This is a best-effort desktop guard, not an isolation/security boundary. A
    dedicated test account/VM without sensitive windows is still required.
    """
    def __init__(self, *, blocked_apps=None, max_width=1280,
                 smooth_cursor=True, backend=None):
        self._backend = backend if backend is not None else NativeWindowsBackend()
        self._blocked_apps = {self._normalize(a) for a in (blocked_apps or [])}
        self._halted = threading.Event()
        self._lock = threading.RLock()
        self._button_lock = threading.RLock()
        self._buttons_down = set()
        self._max_width = max_width
        self._screen_w, self._screen_h = self._backend.size()
        self._set_capture_size()

    @staticmethod
    def _normalize(name):
        return name.strip().casefold().removesuffix(".exe")

    def _set_capture_size(self):
        ratio = min(1.0, self._max_width / self._screen_w)
        self._cap_w = round(self._screen_w * ratio)
        self._cap_h = round(self._screen_h * ratio)

    @property
    def display_size(self):
        return self._cap_w, self._cap_h

    @property
    def backing_scale(self):
        return 1.0

    @property
    def is_halted(self):
        return self._halted.is_set()

    def halt(self):
        # Never waits for asyncio or the capture lock.
        self._halted.set()
        with self._button_lock:
            for name in tuple(self._buttons_down):
                try:
                    self._backend.button(name, False)
                except Exception:
                    # The halt latch must survive OS/session teardown.
                    pass
                finally:
                    self._buttons_down.discard(name)

    def _button(self, name, pressed):
        with self._button_lock:
            if pressed:
                self._guard()
                self._buttons_down.add(name)
            try:
                self._backend.button(name, pressed)
            finally:
                if not pressed:
                    self._buttons_down.discard(name)

    @staticmethod
    def permission_status():
        # Windows has no equivalent of macOS permission preflights. Actual
        # capture/hotkey registration are verified by onboard/startup.
        return {}

    def active_app(self):
        return self._backend.active_app()

    def _guard(self, *, capture=False):
        if self.is_halted:
            raise DesktopHaltedError("Emergency stop is latched; restart the session.")
        try:
            front = self.active_app()
            names = [front]
            if capture:
                names += self._backend.visible_apps()
            if not front or any(self._normalize(n) in self._blocked_apps for n in names):
                raise BlockedAppError("Blocked or unknown app; refusing desktop access.")
        except BlockedAppError:
            raise
        except Exception as exc:
            raise BlockedAppError("Cannot inspect desktop apps; refusing access.") from exc
        return front

    def _to_logical(self, x, y):
        return (max(0, min(self._screen_w - 1, round(x * self._screen_w / self._cap_w))),
                max(0, min(self._screen_h - 1, round(y * self._screen_h / self._cap_h))))

    @staticmethod
    def _jpeg(image):
        output = io.BytesIO()
        image.convert("RGB").save(output, "JPEG", quality=85)
        return output.getvalue()

    def screenshot(self):
        with self._lock:
            self._guard(capture=True)
            image = self._backend.capture()
            self._screen_w, self._screen_h = image.size
            self._set_capture_size()
            image = image.resize(self.display_size)
            # Discard pixels if focus changed or a blocked window appeared.
            self._guard(capture=True)
            return self._jpeg(image), self.backing_scale

    def latest_screenshot(self, *, max_age_sec=2.0):
        # Deliberately do not reuse a possibly sensitive cached frame.
        data, _ = self.screenshot()
        self._guard(capture=True)
        return data, self.active_app()

    def screenshot_crop(self, x0, y0, x1, y1):
        from PIL import Image
        data, _ = self.screenshot()
        image = Image.open(io.BytesIO(data))
        x0, y0 = max(0, min(image.width - 1, x0)), max(0, min(image.height - 1, y0))
        x1, y1 = max(x0 + 1, min(image.width, x1)), max(y0 + 1, min(image.height, y1))
        result = self._jpeg(image.crop((x0, y0, x1, y1)))
        self._guard(capture=True)
        return result

    def cursor_position(self):
        self._guard()
        x, y = self._backend.position()
        return round(x * self._cap_w / self._screen_w), round(y * self._cap_h / self._screen_h)

    def move(self, x, y):
        self._guard()
        self._backend.move(*self._to_logical(x, y))

    def mouse_down(self, x=None, y=None):
        if x is not None and y is not None:
            self.move(x, y)
        self._guard()
        self._button("left", True)

    def mouse_up(self, x=None, y=None):
        # Releases must work even after the stop/guard trips.
        self._button("left", False)

    def click(self, x=None, y=None, *, button="left", double=False, clicks=1):
        if button not in {"left", "right", "middle"}:
            raise ValueError("Unsupported mouse button")
        if x is not None and y is not None:
            self.move(x, y)
        for _ in range(2 if double else max(1, min(3, clicks))):
            self._guard()
            try:
                self._button(button, True)
            finally:
                self._button(button, False)
            time.sleep(0.03)

    def drag(self, x1, y1, x2, y2):
        self.move(x1, y1)
        try:
            self.mouse_down()
            # Short guarded steps allow the OS-thread kill switch to interrupt.
            for step in range(1, 21):
                self.move(x1 + (x2 - x1) * step / 20, y1 + (y2 - y1) * step / 20)
                time.sleep(0.01)
        finally:
            self.mouse_up()

    def type_text(self, text):
        for char in text:
            self._guard()
            key = {"\n": "enter", "\t": "tab", "\r": "enter"}.get(char, char)
            try:
                self._backend.key(key, True)
            finally:
                self._backend.key(key, False)

    def hold_key(self, keys, duration):
        pressed = []
        try:
            for key in keys:
                self._guard()
                self._backend.key(key, True)
                pressed.append(key)
            deadline = time.monotonic() + min(5.0, max(0, duration))
            while time.monotonic() < deadline:
                self._guard()
                time.sleep(0.01)
        finally:
            for key in reversed(pressed):
                self._backend.key(key, False)

    def hotkey(self, keys):
        self.hold_key(keys, 0.025)

    def scroll(self, x=None, y=None, dx=0, dy=0):
        if x is not None and y is not None:
            self.move(x, y)
        self._guard()
        self._backend.scroll(dx, dy)
