"""Independent global Cmd+Shift+Esc emergency kill-switch via Quartz CGEventTap."""

from __future__ import annotations

from collections.abc import Callable
import logging
import threading

import Quartz

logger = logging.getLogger(__name__)

_ESCAPE_KEYCODE = 53
_REQUIRED_MASK = Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskShift


class QuartzKillSwitch:
    """Runs an OS-level Quartz event tap on its own daemon thread outside asyncio."""

    def __init__(self, on_trigger: Callable[[], None]) -> None:
        self._on_trigger = on_trigger
        self._thread: threading.Thread | None = None
        self._runloop = None
        self._tap = None
        self._ready = threading.Event()
        self.active = False

    def start(self, *, timeout: float = 2.0) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return self.active
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run, name="quartz-killswitch", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=timeout)
        return self.active

    def _run(self) -> None:
        def _callback(_proxy, event_type, event, _refcon):
            if event_type in (
                Quartz.kCGEventTapDisabledByTimeout,
                Quartz.kCGEventTapDisabledByUserInput,
            ):
                if self._tap is not None:
                    logger.warning("Quartz kill-switch event tap disabled by macOS; re-enabling.")
                    Quartz.CGEventTapEnable(self._tap, True)
                return event
            if event_type == Quartz.kCGEventKeyDown:
                keycode = Quartz.CGEventGetIntegerValueField(
                    event, Quartz.kCGKeyboardEventKeycode
                )
                flags = Quartz.CGEventGetFlags(event)
                if keycode == _ESCAPE_KEYCODE and (flags & _REQUIRED_MASK) == _REQUIRED_MASK:
                    logger.critical(
                        "!!! EMERGENCY KILL-SWITCH TRIGGERED (Cmd+Shift+Esc) — HALTING DESKTOP INPUT !!!"
                    )
                    try:
                        self._on_trigger()
                    except Exception:
                        logger.exception("Error inside kill-switch callback")
            return event

        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown),
            _callback,
            None,
        )
        if tap is None:
            logger.warning(
                "Could not start Cmd+Shift+Esc Quartz kill-switch (CGEventTapCreate returned None). "
                "Grant Accessibility & Input Monitoring in System Settings -> Privacy & Security."
            )
            self.active = False
            self._ready.set()
            return

        self._tap = tap
        source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
        self._runloop = Quartz.CFRunLoopGetCurrent()
        Quartz.CFRunLoopAddSource(self._runloop, source, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)
        self.active = True
        self._ready.set()
        logger.info("Independent Cmd+Shift+Esc Quartz kill-switch armed.")
        Quartz.CFRunLoopRun()

    def stop(self) -> None:
        if self._tap is not None:
            Quartz.CGEventTapEnable(self._tap, False)
            Quartz.CFMachPortInvalidate(self._tap)
            self._tap = None
        if self._runloop is not None:
            Quartz.CFRunLoopStop(self._runloop)
            self._runloop = None
        self.active = False
