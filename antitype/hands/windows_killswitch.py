"""Ctrl+Alt+F10 via a Win32 message pump on its own native Python thread."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import threading


class WindowsKillSwitch:
    def __init__(self, on_trigger):
        self._on_trigger = on_trigger
        self._thread = None
        self._thread_id = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self.active = False

    def start(self, *, timeout=2.0):
        if self._thread and self._thread.is_alive():
            return self.active
        self._ready.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="win32-killswitch", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self.stop()
            return False
        return self.active

    def _run(self):
        registered = False
        try:
            user32 = ctypes.windll.user32
            self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
            message = wintypes.MSG()
            # Ctrl + Alt + F10, MOD_NOREPEAT. No Task Manager collision.
            registered = bool(user32.RegisterHotKey(None, 1, 0x0002 | 0x0001 | 0x4000, 0x79))
            if not registered or self._stop.is_set():
                return
            self.active = True
            self._ready.set()
            while not self._stop.is_set():
                result = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
                if result <= 0:
                    break
                if message.message == 0x0312 and message.wParam == 1:  # WM_HOTKEY
                    self._on_trigger()
        finally:
            if registered:
                ctypes.windll.user32.UnregisterHotKey(None, 1)
            self.active = False
            self._ready.set()
            # Loss of the independent safety listener always halts the session.
            self._on_trigger()

    def stop(self):
        self._stop.set()
        if self._thread_id is not None:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self.active = False
