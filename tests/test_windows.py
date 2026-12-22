"""No desktop/API access: injected backend exercises Windows safety contracts."""
import ctypes
import io
import threading
import unittest
from unittest import mock

from PIL import Image

from antitype.hands.errors import BlockedAppError, DesktopHaltedError
from antitype.hands.windows_desktop import WindowsDesktopController, NativeWindowsBackend
from antitype.hands.windows_killswitch import WindowsKillSwitch


class FakeBackend:
    def __init__(self):
        self.front = "notepad.exe"
        self.visible = ["notepad.exe"]
        self.events = []
        self.after_capture = None
        self.after_key = None

    def size(self):
        return 1920, 1080

    def active_app(self):
        return self.front

    def visible_apps(self):
        return self.visible

    def capture(self):
        if self.after_capture:
            self.after_capture()
        return Image.new("RGB", self.size(), color="blue")

    def move(self, x, y):
        self.events.append(("move", x, y))

    def button(self, name, pressed):
        self.events.append(("button", name, pressed))

    def key(self, key, pressed):
        self.events.append(("key", key, pressed))
        if self.after_key and pressed:
            self.after_key()

    def scroll(self, dx, dy):
        self.events.append(("scroll", dx, dy))

    def position(self):
        return 960, 540


class WindowsDesktopTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.desktop = WindowsDesktopController(
            blocked_apps=["1Password", "KeePass.exe"], backend=self.backend)

    def test_windows_password_managers_in_safe_defaults(self):
        from antitype.config import SafetyConfig
        names = {WindowsDesktopController._normalize(n) for n in SafetyConfig().blocked_apps}
        self.assertTrue({"1password", "keepass", "keepassxc"}.issubset(names))

    def test_primary_monitor_selected_by_origin_not_enumeration_order(self):
        capture = mock.Mock(monitors=[{}, {"left": -1920, "top": 0}, {"left": 0, "top": 0}])
        self.assertIs(NativeWindowsBackend._primary(capture), capture.monitors[2])

    def test_halt_stays_latched_when_button_release_fails(self):
        self.desktop.mouse_down()
        self.backend.button = mock.Mock(side_effect=OSError("session lost"))
        self.desktop.halt()
        self.assertTrue(self.desktop.is_halted)

    def test_capture_discarded_when_halted_during_capture(self):
        self.backend.after_capture = self.desktop.halt
        with self.assertRaises(DesktopHaltedError):
            self.desktop.screenshot()

    def test_modifiers_released_on_blocked_focus_change(self):
        self.backend.after_key = lambda: setattr(self.backend, "front", "1Password.exe")
        with self.assertRaises(BlockedAppError):
            self.desktop.hold_key(["ctrl", "v"], 1)
        self.assertEqual(self.backend.events[-1], ("key", "ctrl", False))

    def test_primary_monitor_scaled_coordinates_and_capture(self):
        self.assertEqual(self.desktop.display_size, (1280, 720))
        self.desktop.move(640, 360)
        self.assertEqual(self.backend.events, [("move", 960, 540)])
        self.assertEqual(self.desktop.cursor_position(), (640, 360))
        image, scale = self.desktop.screenshot()
        self.assertEqual(Image.open(io.BytesIO(image)).size, (1280, 720))
        self.assertEqual(scale, 1)
        self.desktop.move(-5, 9000)
        self.assertEqual(self.backend.events[-1], ("move", 0, 1079))

    def test_blocked_app_case_insensitive_with_exe_suffix(self):
        self.backend.front = "KEEPASS.EXE"
        operations = [
            lambda: self.desktop.move(10, 10), self.desktop.click,
            lambda: self.desktop.type_text("secret"), self.desktop.screenshot,
            self.desktop.latest_screenshot,
            lambda: self.desktop.screenshot_crop(0, 0, 10, 10),
            lambda: self.desktop.hotkey(["ctrl", "v"]),
            self.desktop.scroll, self.desktop.mouse_down,
        ]
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(BlockedAppError):
                operation()
        self.assertEqual(self.backend.events, [])

    def test_visible_blocked_background_window_prevents_all_capture_paths(self):
        self.backend.visible.append("1Password.exe")
        for operation in [self.desktop.screenshot, self.desktop.latest_screenshot,
                          lambda: self.desktop.screenshot_crop(0, 0, 10, 10)]:
            with self.assertRaises(BlockedAppError):
                operation()

    def test_app_inspection_fails_closed(self):
        self.backend.active_app = mock.Mock(side_effect=PermissionError("protected"))
        with self.assertRaises(BlockedAppError):
            self.desktop.click()
        self.assertEqual(self.backend.events, [])

    def test_capture_discarded_when_blocked_app_appears(self):
        self.backend.after_capture = lambda: self.backend.visible.append("1Password")
        with self.assertRaises(BlockedAppError):
            self.desktop.screenshot()

    def test_no_stale_capture_cache(self):
        self.desktop.latest_screenshot()
        self.backend.front = "1Password"
        with self.assertRaises(BlockedAppError):
            self.desktop.latest_screenshot()

    def test_stop_latched_and_no_further_input_or_capture(self):
        self.desktop.halt()
        with self.assertRaises(DesktopHaltedError):
            self.desktop.click()
        with self.assertRaises(DesktopHaltedError):
            self.desktop.screenshot()
        self.assertTrue(self.desktop.is_halted)
        self.assertEqual(self.backend.events, [])

    def test_stop_releases_separately_held_mouse_button(self):
        self.desktop.mouse_down()
        self.desktop.halt()
        self.assertEqual(self.backend.events[-1], ("button", "left", False))

    def test_unicode_and_release_on_mid_typing_stop(self):
        self.desktop.type_text("ü\n")
        self.assertIn(("key", "ü", True), self.backend.events)
        self.assertIn(("key", "enter", True), self.backend.events)
        self.backend.events.clear()
        self.backend.after_key = self.desktop.halt
        with self.assertRaises(DesktopHaltedError):
            self.desktop.type_text("abc")
        self.assertEqual(self.backend.events, [("key", "a", True), ("key", "a", False)])

    def test_modifiers_released_on_halt_and_blocked_focus_change(self):
        self.backend.after_key = self.desktop.halt
        with self.assertRaises(DesktopHaltedError):
            self.desktop.hold_key(["ctrl", "c"], 1)
        self.assertEqual(self.backend.events[-1], ("key", "ctrl", False))

    def test_drag_release_after_halt(self):
        original = self.backend.move
        count = 0
        def move(x, y):
            nonlocal count
            original(x, y)
            count += 1
            if count > 1:
                self.desktop.halt()
        self.backend.move = move
        with self.assertRaises(DesktopHaltedError):
            self.desktop.drag(0, 0, 100, 100)
        self.assertEqual(self.backend.events[-1], ("button", "left", False))

    def test_crop_uses_fresh_capture_and_bounds(self):
        result = self.desktop.screenshot_crop(-10, -20, 10, 20)
        self.assertEqual(Image.open(io.BytesIO(result)).size, (10, 20))


class WindowsKillSwitchTests(unittest.TestCase):
    def test_registration_failure_halts_and_returns_false(self):
        callback = mock.Mock()
        user32 = mock.Mock()
        user32.RegisterHotKey.return_value = 0
        native = mock.Mock(user32=user32)
        with mock.patch.object(ctypes, "windll", native, create=True):
            switch = WindowsKillSwitch(callback)
            self.assertFalse(switch.start())
            switch.stop()
        callback.assert_called()
        user32.RegisterHotKey.assert_called_once_with(None, 1, 0x4003, 0x79)

    def test_callback_runs_independently_from_event_loop_and_listener_loss_halts(self):
        threads = []
        user32 = mock.Mock()
        user32.RegisterHotKey.return_value = 1
        def get_message(pointer, *_):
            if not threads:
                pointer._obj.message = 0x312
                pointer._obj.wParam = 1
                return 1
            return 0
        user32.GetMessageW.side_effect = get_message
        native = mock.Mock(user32=user32)
        with mock.patch.object(ctypes, "windll", native, create=True):
            switch = WindowsKillSwitch(lambda: threads.append(threading.current_thread().name))
            switch.start()
            switch.stop()
        self.assertTrue(threads)
        self.assertTrue(all(name == "win32-killswitch" for name in threads))
        user32.UnregisterHotKey.assert_called_once()

    def test_stop_posts_quit_and_joins_thread(self):
        user32 = mock.Mock()
        received = threading.Event()
        user32.RegisterHotKey.return_value = 1
        user32.GetMessageW.side_effect = lambda *_: received.wait(1) and 0
        user32.PostThreadMessageW.side_effect = lambda *_: received.set()
        native = mock.Mock(user32=user32)
        with mock.patch.object(ctypes, "windll", native, create=True):
            switch = WindowsKillSwitch(mock.Mock())
            self.assertTrue(switch.start())
            switch.stop()
        self.assertFalse(switch.active)
        self.assertFalse(switch._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
