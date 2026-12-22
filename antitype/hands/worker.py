"""Async cross-platform Computer-Use Worker powered by claude-sonnet-5-5 and TaskBus."""

from __future__ import annotations

import asyncio
import base64
import logging
import platform
import time
from typing import Any

import anthropic

from antitype.bus import InMemoryTaskBus
from antitype.config import AnthropicConfig, resolve_env
from antitype.hands.desktop import (
    BlockedAppError,
    DesktopHaltedError,
    DesktopController,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are Antitype's autonomous computer-use worker executing a task on the user's desktop.

Rules:
- Operate cleanly, carefully, and visibly on the desktop. Never touch password managers, Keychain Access, or financial/destructive actions.
- Before every tool call, output a crisp 3-5 word present-participle intent label ending with "…" (e.g., "Opening Spotlight…", "Launching TextEdit…", "Drafting coffee-break note…"). No long explanations or markdown.
- When using Windows Start/search (Super key or Ctrl+Esc), macOS Spotlight (Cmd+Space), or any search/autocomplete popup, NEVER press Return in the same turn as typing the query. Stop after typing so you can inspect the screenshot first and verify the highlighted top result is actually the intended Application (not a file or folder with a similar name). If the wrong item is highlighted, refine the query, use arrow keys, or click the intended Application entry directly. Use Windows shortcuts on Windows (Ctrl+C/V, Super for Start), not macOS Cmd shortcuts.
- Always check the `Active app:` line and screenshot after opening or switching apps; if the wrong file or app opened, close it cleanly and retry.
- If a `[LIVE USER REDIRECT]` arrives, acknowledge it and pivot to it cleanly right away.
- When the task is complete, reply with a concise 3-6 word summary (e.g., "Drafted coffee-break note.") and do not issue more tool calls.
"""


_SYSTEM_PROMPT += f"\nHost operating system: {platform.system()}. Use its native shortcuts.\n"

def _parse_keys(raw: str) -> list[str]:
    return [k.strip().lower() for k in raw.replace("+", " ").split() if k.strip()]


def _is_search_launcher_hotkey(name: str, inp: dict[str, Any]) -> bool:
    if name.lower() not in ("key", "hold_key"):
        return False
    keys = _parse_keys(str(inp.get("text", "")))
    has_cmd = any(
        k in ("cmd", "command", "super", "super_l", "super_r", "meta", "meta_l", "meta_r")
        for k in keys
    )
    has_alt = any(k in ("alt", "alt_l", "alt_r", "option") for k in keys)
    return ((has_cmd or has_alt) and "space" in keys) or (has_cmd and len(keys) == 1) or ("ctrl" in keys and "esc" in keys)


def _is_confirm_key(name: str, inp: dict[str, Any]) -> bool:
    if name.lower() not in ("key", "hold_key"):
        return False
    keys = _parse_keys(str(inp.get("text", "")))
    return any(k in ("return", "enter") for k in keys)


def _closes_search_popup(name: str, inp: dict[str, Any]) -> bool:
    action = name.lower()
    if action in ("left_click", "double_click", "triple_click", "right_click"):
        return True
    if action in ("key", "hold_key"):
        keys = _parse_keys(str(inp.get("text", "")))
        return any(k in ("return", "enter", "escape", "esc") for k in keys)
    return False


def _clean_intent(text_notes: list[str], tool_blocks: list[Any]) -> str:
    """Return Claude's short intent string, or infer a clean human-readable fallback."""
    if text_notes:
        first_line = text_notes[0].splitlines()[0].strip().strip("*_`\"' ")
        if first_line:
            if len(first_line) > 52:
                first_line = first_line[:51].rstrip(" .,;:") + "…"
            return first_line

    for block in tool_blocks:
        name = str(getattr(block, "name", "")).lower()
        inp = (
            block.input.model_dump()
            if hasattr(block.input, "model_dump")
            else dict(getattr(block, "input", {}) or {})
        )
        if name == "key":
            combo = str(inp.get("text", "")).lower().replace(" ", "")
            if ("cmd" in combo or "super" in combo or "command" in combo) and "space" in combo:
                return "Opening Spotlight…"
            if ("cmd" in combo or "super" in combo or "command" in combo) and combo.endswith("+n"):
                return "Creating new document…"
            if combo in ("return", "enter"):
                return "Confirming selection…"
            return "Pressing shortcut…"
        if name == "type":
            typed = str(inp.get("text", "")).strip().splitlines()[0] if inp.get("text") else ""
            if 0 < len(typed) <= 22:
                return f"Typing “{typed}”…"
            return "Typing text…"
        if name in ("left_click", "double_click", "triple_click", "right_click"):
            return "Selecting on screen…"
        if name == "scroll":
            return "Scrolling view…"
        if name in ("screenshot", "zoom"):
            return "Inspecting screen…"
        if name == "wait":
            return "Waiting for app…"
    return "Working on desktop…"


def _block_type(block: Any) -> str:
    if isinstance(block, dict):
        return str(block.get("type", ""))
    return str(getattr(block, "type", ""))


def _prune_old_screenshots(
    messages: list[dict[str, Any]], *, keep_last: int = 3, prune_above: int = 6
) -> None:
    """Batch-prune old base64 screenshots so prompt caching hits across intermediate steps."""
    image_slots: list[tuple[int, list[dict[str, Any]], int]] = []
    for msg_idx, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                inner = block.get("content")
                if isinstance(inner, list):
                    for idx, sub in enumerate(inner):
                        if isinstance(sub, dict) and sub.get("type") == "image":
                            image_slots.append((msg_idx, inner, idx))

    if len(image_slots) <= max(keep_last, prune_above):
        return
    to_prune = image_slots[:-keep_last] if keep_last > 0 else image_slots
    if not to_prune:
        return

    first_mutated_idx = min(msg_idx for msg_idx, _, _ in to_prune)
    for _, inner, idx in to_prune:
        inner[idx] = {"type": "text", "text": "[earlier screenshot omitted]"}

    # Anthropic cryptographically binds `thinking` block signatures to the exact prefix.
    # Strip thinking blocks from assistant turns after any pruned screenshot.
    for msg_idx in range(first_mutated_idx + 1, len(messages)):
        msg = messages[msg_idx]
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        filtered = [
            b for b in content if _block_type(b) not in ("thinking", "redacted_thinking")
        ]
        msg["content"] = filtered if filtered else [{"type": "text", "text": "..."}]


def _mark_rolling_cache_breakpoint(messages: list[dict[str, Any]]) -> None:
    """Place a single rolling ephemeral cache breakpoint on the latest user message."""
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and "cache_control" in block:
                    del block["cache_control"]

    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list) and content and isinstance(content[-1], dict):
            content[-1]["cache_control"] = {"type": "ephemeral"}
            break


def _image_block(jpeg_bytes: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(jpeg_bytes).decode("ascii"),
        },
    }


def _is_retryable_anthropic_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            anthropic.RateLimitError,
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
        ),
    ):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in (408, 409, 429, 500, 502, 503, 504, 529)
    return False


class ComputerUseWorker:
    """Async desktop-control loop coordinated with the Voice Brain via TaskBus."""

    def __init__(
        self,
        *,
        cfg: AnthropicConfig,
        desktop: DesktopController,
        bus: InMemoryTaskBus,
    ) -> None:
        self._cfg = cfg
        self._desktop = desktop
        self._bus = bus
        self._client = anthropic.AsyncAnthropic(
            api_key=resolve_env(cfg.api_key_env),
            max_retries=0,
        )

    def _screenshot_blocks(self, *, settle_sec: float = 0.0) -> list[dict[str, Any]]:
        if settle_sec > 0:
            time.sleep(settle_sec)
        jpeg_bytes, _scale = self._desktop.screenshot()
        active = self._desktop.active_app() or "unknown"
        return [
            {"type": "text", "text": f"Active app: {active}"},
            _image_block(jpeg_bytes),
        ]

    def _execute_member_sync(
        self,
        name: str,
        inp: dict[str, Any],
        *,
        take_screenshot: bool,
        strip_trailing_newlines: bool = False,
    ) -> list[dict[str, Any]]:
        action = name.lower()
        coord = inp.get("coordinate")
        x = int(coord[0]) if coord is not None else None
        y = int(coord[1]) if coord is not None else None

        if action == "screenshot":
            return self._screenshot_blocks()
        if action == "zoom":
            region = inp["region"]
            cropped = self._desktop.screenshot_crop(
                int(region[0]), int(region[1]), int(region[2]), int(region[3])
            )
            return [_image_block(cropped)]
        if action == "cursor_position":
            cx, cy = self._desktop.cursor_position()
            return [{"type": "text", "text": f"{cx},{cy}"}]

        note: str | None = None
        if action == "mouse_move":
            assert x is not None and y is not None
            self._desktop.move(x, y)
        elif action == "left_click":
            self._desktop.click(x, y, button="left")
        elif action == "right_click":
            self._desktop.click(x, y, button="right")
        elif action == "middle_click":
            self._desktop.click(x, y, button="middle")
        elif action == "double_click":
            self._desktop.click(x, y, button="left", double=True)
        elif action == "triple_click":
            self._desktop.click(x, y, button="left", clicks=3)
        elif action == "left_mouse_down":
            self._desktop.mouse_down(x, y)
        elif action == "left_mouse_up":
            self._desktop.mouse_up(x, y)
        elif action == "left_click_drag":
            start = inp["start_coordinate"]
            assert x is not None and y is not None
            self._desktop.drag(int(start[0]), int(start[1]), x, y)
        elif action == "type":
            text = str(inp.get("text", ""))
            if strip_trailing_newlines and ("\n" in text or "\r" in text):
                text = text.replace("\r", "").replace("\n", "")
                note = (
                    "Typed without pressing Return so you can inspect the screenshot "
                    "and verify the highlighted Spotlight match first."
                )
            self._desktop.type_text(text)
        elif action == "key":
            raw = str(inp.get("text", ""))
            keys = _parse_keys(raw)
            repeat = max(1, int(inp.get("repeat") or 1))
            for _ in range(repeat):
                self._desktop.hotkey(keys)
        elif action == "hold_key":
            raw = str(inp.get("text", ""))
            keys = _parse_keys(raw)
            duration = min(5.0, max(0.1, float(inp.get("duration", 1))))
            self._desktop.hold_key(keys, duration)
        elif action == "scroll":
            direction = str(inp.get("scroll_direction", "down")).lower()
            amount = int(inp.get("scroll_amount", 3))
            dx = -amount if direction == "left" else (amount if direction == "right" else 0)
            dy = amount if direction == "up" else (-amount if direction == "down" else 0)
            self._desktop.scroll(x, y, dx, dy)
        elif action == "wait":
            time.sleep(min(5.0, max(0.1, float(inp.get("duration", 1)))))
        else:
            return [{"type": "text", "text": f"Unsupported computer action: {action}"}]

        if take_screenshot:
            settle = 0.30 if action == "type" else 0.15
            blocks = self._screenshot_blocks(settle_sec=settle)
            if note:
                return [{"type": "text", "text": note}, *blocks]
            return blocks
        if note:
            return [{"type": "text", "text": note}]
        return [{"type": "text", "text": "ok"}]

    def _safe_screenshot_blocks(self) -> tuple[list[dict[str, Any]], str | None]:
        try:
            return (self._screenshot_blocks(), None)
        except BlockedAppError as exc:
            logger.warning("[Hands] Blocked app guard on screenshot: %s", exc)
            return ([{"type": "text", "text": f"Screen capture unavailable: {exc}"}], str(exc))

    async def _wait_for_redirect_or_halt(self) -> bool:
        """Wait until a redirect arrives (returns True) or the worker is halted (returns False)."""
        while True:
            ver = self._bus.state_version
            state = self._bus.get_status()
            if self._desktop.is_halted or state.status == "halted":
                return False
            if state.pending_redirect:
                return True
            await self._bus.wait_for_change(ver)

    async def _create_message_with_retry(
        self,
        *,
        system: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        max_attempts: int = 3,
        base_delay: float = 1.0,
    ) -> Any:
        for attempt in range(1, max_attempts + 1):
            if self._desktop.is_halted or self._bus.get_status().status == "halted":
                raise DesktopHaltedError("Desktop input halted by emergency kill-switch.")
            try:
                return await self._client.messages.create(
                    model=self._cfg.model,
                    max_tokens=2048,
                    system=system,
                    tools=tools,
                    messages=messages,
                    output_config={"effort": self._cfg.hands_effort},
                )
            except Exception as exc:
                if (
                    attempt >= max_attempts
                    or not _is_retryable_anthropic_error(exc)
                    or self._desktop.is_halted
                    or self._bus.get_status().status == "halted"
                ):
                    if isinstance(exc, anthropic.APIStatusError):
                        logger.error(
                            "[Hands] Anthropic API error %s: %s",
                            exc.status_code,
                            exc.body,
                        )
                    raise
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "[Hands] Transient Anthropic error (%s); retrying in %.1fs (%d/%d)...",
                    exc,
                    delay,
                    attempt,
                    max_attempts,
                )
                ver = self._bus.state_version
                await self._bus.wait_for_change(ver, timeout=delay)
                if self._desktop.is_halted or self._bus.get_status().status == "halted":
                    raise DesktopHaltedError("Desktop input halted during retry backoff.") from exc

    async def run(
        self, *, max_steps: int = 25, stay_alive_for_redirects: bool = False
    ) -> None:
        state = self._bus.get_status()
        task = state.task or "Inspect the desktop and report what is open."
        logger.info("[Hands] Starting task: %s", task)

        try:
            await self._run_loop(
                task=task,
                max_steps=max_steps,
                stay_alive_for_redirects=stay_alive_for_redirects,
            )
        except asyncio.CancelledError:
            raise
        except DesktopHaltedError:
            logger.warning("[Hands] Worker stopped by emergency kill-switch.")
        except Exception as exc:
            logger.exception("[Hands] Worker failed: %s", exc)
            self._bus.mark_failed(str(exc))
        finally:
            try:
                await self._client.close()
            except Exception:
                logger.debug("[Hands] AsyncAnthropic close skipped", exc_info=True)

    async def _run_loop(
        self, *, task: str, max_steps: int, stay_alive_for_redirects: bool
    ) -> None:
        last_blocked_app: str | None = None

        def _notify_blocked(detail: str) -> None:
            nonlocal last_blocked_app
            app = self._desktop.active_app() or "a blocked app"
            if last_blocked_app != app:
                last_blocked_app = app
                self._bus.emit("task_blocked", {"app": app, "detail": detail})

        try:
            init_blocks, init_blocked = await asyncio.to_thread(self._safe_screenshot_blocks)
        except DesktopHaltedError:
            logger.warning("[Hands] Halted by kill-switch before initial screenshot.")
            return
        if init_blocked:
            _notify_blocked(init_blocked)

        # ComputerToolset20260801Param carries only `type`, optional `configs`, and `cache_control`.
        tools: list[dict[str, Any]] = [
            {
                "type": self._cfg.computer_toolset,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        system = [
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Task: {task}"},
                    *init_blocks,
                ],
            }
        ]

        step = 0
        steps_in_round = 0
        search_popup_open = False
        while True:
            if self._desktop.is_halted or self._bus.get_status().status == "halted":
                logger.warning("[Hands] Halted by kill-switch before step %d.", step + 1)
                return

            while True:
                ver = self._bus.state_version
                cur = self._bus.get_status()
                if self._desktop.is_halted or cur.status == "halted":
                    return
                if cur.status != "paused":
                    break
                await self._bus.wait_for_change(ver)

            redirect = self._bus.pop_redirect()
            if redirect:
                logger.info("[Hands] Applying live redirect: %s", redirect)
                self._bus.report_step(f"Switching to: {redirect}")
                self._bus.emit("task_step", {"summary": f"Switching to: {redirect}"})
                try:
                    fresh_blocks, fresh_blocked = await asyncio.to_thread(
                        self._safe_screenshot_blocks
                    )
                except DesktopHaltedError:
                    logger.warning("[Hands] Halted by kill-switch during redirect.")
                    return
                if fresh_blocked:
                    _notify_blocked(fresh_blocked)
                else:
                    last_blocked_app = None
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"[LIVE USER REDIRECT]: {redirect}. Acknowledge and prioritize this immediately.",
                            },
                            *fresh_blocks,
                        ],
                    }
                )
                steps_in_round = 0
                search_popup_open = False

            if steps_in_round >= max_steps:
                if not stay_alive_for_redirects:
                    logger.info("[Hands] Reached max_steps=%d.", max_steps)
                    self._bus.mark_done(reason="max_steps")
                    return
                logger.info(
                    "[Hands] Reached max_steps=%d for current task; standing by for redirects...",
                    max_steps,
                )
                self._bus.mark_done(reason="max_steps")
                if not await self._wait_for_redirect_or_halt():
                    return
                continue

            step += 1
            steps_in_round += 1
            _prune_old_screenshots(messages, keep_last=3, prune_above=6)
            _mark_rolling_cache_breakpoint(messages)

            response = await self._create_message_with_retry(
                system=system,
                tools=tools,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            tool_blocks = [b for b in response.content if b.type == "tool_use"]
            text_notes = [
                b.text.strip()
                for b in response.content
                if b.type == "text" and b.text.strip()
            ]
            tool_results: list[dict[str, Any]] = []

            saw_type = False
            defer_rest = False
            for idx, block in enumerate(tool_blocks):
                is_last = idx == len(tool_blocks) - 1
                inp = (
                    block.input.model_dump()
                    if hasattr(block.input, "model_dump")
                    else dict(block.input)
                )
                toolset_name = getattr(block, "toolset_name", None)
                try:
                    if (
                        not defer_rest
                        and search_popup_open
                        and saw_type
                        and _is_confirm_key(block.name, inp)
                    ):
                        defer_rest = True
                        logger.info(
                            "[Hands] Pausing blind %s after search/launcher typing so model can inspect screen first.",
                            block.name,
                        )
                        msg_text = (
                            "Paused before pressing Return so you can inspect the screenshot "
                            "first and verify the highlighted item/application before confirming."
                        )
                        if is_last:
                            blocks = await asyncio.to_thread(
                                self._screenshot_blocks, settle_sec=0.30
                            )
                            content = [{"type": "text", "text": msg_text}, *blocks]
                        else:
                            content = [{"type": "text", "text": msg_text}]
                    elif defer_rest:
                        msg_text = (
                            "Deferred because the preceding Return was paused for visual verification."
                        )
                        if is_last:
                            blocks = await asyncio.to_thread(
                                self._screenshot_blocks, settle_sec=0.30
                            )
                            content = [{"type": "text", "text": msg_text}, *blocks]
                        else:
                            content = [{"type": "text", "text": msg_text}]
                    else:
                        if _is_search_launcher_hotkey(block.name, inp):
                            search_popup_open = True
                        stripped_search_enter = (
                            search_popup_open
                            and block.name.lower() == "type"
                            and ("\n" in str(inp.get("text", "")) or "\r" in str(inp.get("text", "")))
                        )
                        content = await asyncio.to_thread(
                            self._execute_member_sync,
                            block.name,
                            inp,
                            take_screenshot=is_last,
                            strip_trailing_newlines=search_popup_open,
                        )
                        if block.name.lower() == "type":
                            saw_type = True
                        if stripped_search_enter:
                            defer_rest = True
                        elif _closes_search_popup(block.name, inp):
                            search_popup_open = False
                    res_block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                    }
                    if toolset_name:
                        res_block["toolset_name"] = toolset_name
                    tool_results.append(res_block)
                    last_blocked_app = None
                except DesktopHaltedError:
                    logger.warning("[Hands] Action aborted by emergency kill-switch.")
                    return
                except BlockedAppError as exc:
                    logger.warning("[Hands] Blocked app guard: %s", exc)
                    _notify_blocked(str(exc))
                    err_block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "is_error": True,
                        "content": str(exc),
                    }
                    if toolset_name:
                        err_block["toolset_name"] = toolset_name
                    tool_results.append(err_block)

            action_names = [b.name for b in tool_blocks]
            summary = _clean_intent(text_notes, tool_blocks)
            self._bus.report_step(summary)
            self._bus.emit("task_step", {"step": step, "summary": summary})
            logger.info("[Hands] Step %d actions=%s: %s", step, action_names, summary)

            if not tool_results:
                self._bus.mark_done(f"Done: {summary}")
                if not stay_alive_for_redirects:
                    logger.info("[Hands] Task completed in %d steps.", step)
                    return
                logger.info(
                    "[Hands] Task complete after %d steps; standing by for live spoken redirects...",
                    step,
                )
                if not await self._wait_for_redirect_or_halt():
                    return
                continue

            messages.append({"role": "user", "content": tool_results})
