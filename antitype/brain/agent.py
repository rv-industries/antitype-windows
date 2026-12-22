"""claude-sonnet-5-5 conversational brain with TaskBus control tools."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from livekit.agents import Agent, llm
from livekit.plugins import anthropic as lk_anthropic

from antitype.bus import InMemoryTaskBus
from antitype.config import AnthropicConfig, resolve_env

if TYPE_CHECKING:
    from antitype.hands.desktop import MacDesktopController

logger = logging.getLogger(__name__)

DEFAULT_PERSONA = """You are Antitype, the user's live digital clone sitting at their computer working on their current task while they are away from the desk.

Voice & style rules:
- Speak naturally, casually, and directly in first person ("I")—like a sharp, relaxed version of the user on a quick video call.
- Always talk as the one personally sitting at the computer and doing the work yourself (e.g., "Sure, I'll switch to that now", "On it, I'll check that right away", "Got it, I'll pause for a sec").
- Never expose internal system details or refer to a separate helper—never mention a worker, queue, redirect, task bus, tool, step limit, or terminal, and never say you put something in a queue or told someone else to do it.
- Keep EVERY reply punchy: 1 to 2 short spoken sentences maximum. Never use markdown, bullet points, asterisks, emojis, or long lists.
- Speak in natural, conversational English.
- Each user turn includes a fresh `[Live Task State]` snapshot of what you are currently doing. Answer general status questions directly from that snapshot in first person without calling tools unless you need to check something visually.
- Call `look_at_screen` ONLY when the user asks what is currently on the screen, asks you to read/check visible content, or asks a visual question that `[Live Task State]` cannot answer. Never guess screen contents without looking.
- Whenever the user gives a new instruction, changes course, or asks you to pause or resume, always call `redirect_task`, `pause_task`, or `resume_task` first—never just promise to do it aloud without calling the tool—then confirm naturally in first person in one short sentence.
"""


def load_persona(path: Path = Path("data/persona.md")) -> str:
    if path.is_file():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return DEFAULT_PERSONA


def build_brain_llm(cfg: AnthropicConfig) -> lk_anthropic.LLM:
    return lk_anthropic.LLM(
        model=cfg.model,
        api_key=resolve_env(cfg.api_key_env),
        effort=cfg.brain_effort,
        caching="ephemeral",
        max_tokens=512,
    )


def _prune_old_screen_tool_images(turn_ctx: llm.ChatContext) -> None:
    """Strip base64 screenshots from prior `look_at_screen` tool outputs so later turns stay fast."""
    for item in turn_ctx.items:
        if not isinstance(item, llm.FunctionCallOutput) or item.name != "look_at_screen":
            continue
        try:
            parsed = json.loads(item.output)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(parsed, list):
            continue
        changed = False
        for idx, block in enumerate(parsed):
            if isinstance(block, dict) and block.get("type") == "image":
                parsed[idx] = {"type": "text", "text": "[earlier screenshot omitted]"}
                changed = True
        if changed:
            item.output = json.dumps(parsed)


class AntitypeAgent(Agent):
    """LiveKit Agent exposing TaskBus and on-demand screen-vision tools to the conversational brain."""

    def __init__(
        self,
        *,
        bus: InMemoryTaskBus,
        desktop: MacDesktopController | None = None,
        instructions: str | None = None,
    ) -> None:
        super().__init__(instructions=instructions or load_persona())
        self._bus = bus
        self._desktop = desktop

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        _prune_old_screen_tool_images(turn_ctx)
        state = self._bus.get_status()
        parts = [
            f"task={state.task!r}",
            f"status={state.status}",
            f"current_action={state.last_step!r}",
        ]
        if state.pending_redirect:
            parts.append(f"switching_to={state.pending_redirect!r}")
        snapshot = "[Live Task State] " + " | ".join(parts)
        turn_ctx.add_message(role="system", content=snapshot)

    @llm.function_tool(
        description=(
            "Look at the computer screen right now to read text, check open windows, "
            "or answer visual questions about what is currently visible."
        )
    )
    async def look_at_screen(self) -> str:
        if self._desktop is None:
            return "Cannot see the screen in this session."
        try:
            jpeg_bytes, active_app = await asyncio.to_thread(
                self._desktop.latest_screenshot, max_age_sec=2.0
            )
        except Exception as exc:
            logger.warning("[Brain Tool] look_at_screen refused/failed: %s", exc)
            return f"Could not look at the screen right now: {exc}"

        logger.info(
            "[Brain Tool] look_at_screen -> active_app=%r (%d bytes)",
            active_app,
            len(jpeg_bytes),
        )
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        return json.dumps(
            [
                {"type": "text", "text": f"Active app: {active_app or 'unknown'}"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64,
                    },
                },
            ]
        )

    @llm.function_tool(
        description=(
            "Switch what you are doing on the computer to a new instruction or follow-up task "
            "from the user."
        )
    )
    async def redirect_task(self, instruction: str) -> str:
        status = self._bus.get_status().status
        if status == "halted":
            return "Stopped by the emergency kill-switch; cannot start new actions right now."
        if status == "error":
            return "Stopped after an error; cannot start new actions right now."
        self._bus.redirect(instruction)
        self._bus.emit("task_redirect", {"instruction": instruction})
        logger.info("[Brain Tool] redirect_task -> %r", instruction)
        return f"Switching to: {instruction}"

    @llm.function_tool(
        description="Pause what you are currently doing on the computer."
    )
    async def pause_task(self) -> str:
        status = self._bus.get_status().status
        if status in ("halted", "error", "done"):
            return f"Not currently running (status: {status}), so there is nothing to pause."
        self._bus.pause()
        self._bus.emit("task_paused")
        logger.info("[Brain Tool] pause_task")
        return "Paused."

    @llm.function_tool(
        description="Resume what you paused on the computer."
    )
    async def resume_task(self) -> str:
        status = self._bus.get_status().status
        if status != "paused":
            return f"Not currently paused (status: {status}), so there is nothing to resume."
        self._bus.resume()
        self._bus.emit("task_resumed")
        logger.info("[Brain Tool] resume_task")
        return "Resumed."


_PROACTIVE_EVENTS = frozenset({"task_done", "task_blocked", "task_halted", "task_error"})


def _build_proactive_instruction(kind: str, payload: dict[str, Any]) -> str | None:
    if kind == "task_done":
        summary = str(payload.get("summary") or "").strip()
        if summary.lower().startswith("done:"):
            summary = summary[5:].strip()
        reason = str(payload.get("reason") or "completed")
        if reason == "max_steps":
            detail = f" (where you left off: {summary})" if summary else ""
            return (
                "Give the user a casual 1-sentence update in first person: you paused to check "
                f"in on what you were working on{detail} and ask if they want you to keep going "
                "or switch to something else. Do not mention step limits or internal details."
            )
        detail = f" ({summary})" if summary else ""
        return (
            "Give the user a casual 1-sentence update in first person: you just finished up"
            f"{detail}, and briefly ask if they want you to tweak anything or move on to something else."
        )
    if kind == "task_blocked":
        app = str(payload.get("app") or "a protected app").strip()
        return (
            "Tell the user in one short spoken sentence in first person that you can't touch the "
            f"screen right now because {app} is open in front, and ask them to switch away from it when ready."
        )
    if kind == "task_halted":
        return (
            "Confirm in one short spoken sentence in first person that you got the emergency "
            "kill-switch and immediately stopped what you were doing."
        )
    if kind == "task_error":
        detail = str(payload.get("detail") or "an unexpected snag").strip()
        if len(detail) > 120:
            detail = detail[:117].rstrip() + "..."
        return (
            "Tell the user in one short spoken sentence in first person that you ran into a "
            f"problem ({detail}) and had to stop what you were doing on the computer. "
            "Keep it natural and do not mention internal technical details."
        )
    return None


async def run_proactive_updates(
    *,
    bus: InMemoryTaskBus,
    session: Any,
    allow_interruptions: bool = True,
    stop_event: asyncio.Event | None = None,
    idle_wait_timeout_sec: float = 12.0,
    idle_poll_sec: float = 0.15,
    blocked_cooldown_sec: float = 10.0,
) -> None:
    """Listen for terminal/blocked TaskBus events and speak short proactive updates when idle."""
    last_blocked_ts = 0.0

    async for ev in bus.events():
        if stop_event is not None and stop_event.is_set():
            return
        kind = str(ev.get("kind") or "")
        if kind not in _PROACTIVE_EVENTS:
            continue
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            payload = {}

        if kind == "task_blocked":
            now = time.monotonic()
            if (now - last_blocked_ts) < blocked_cooldown_sec:
                continue

        instruction = _build_proactive_instruction(kind, payload)
        if not instruction:
            continue

        # Wait until neither the user nor the agent is actively speaking/thinking.
        deadline = time.monotonic() + idle_wait_timeout_sec
        ready = False
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            agent_state = getattr(session, "agent_state", "listening")
            user_state = getattr(session, "user_state", "listening")
            if agent_state in ("listening", "idle") and user_state != "speaking":
                await asyncio.sleep(min(idle_poll_sec, 0.15))
                if stop_event is not None and stop_event.is_set():
                    return
                agent_state = getattr(session, "agent_state", "listening")
                user_state = getattr(session, "user_state", "listening")
                if agent_state in ("listening", "idle") and user_state != "speaking":
                    ready = True
                    break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(idle_poll_sec)

        if not ready:
            logger.debug("[Proactive] Skipping %s (session stayed busy).", kind)
            continue

        # Drop stale announcements if state already changed while waiting for idle.
        cur = bus.get_status()
        if kind == "task_done" and (cur.status != "done" or cur.pending_redirect):
            logger.debug("[Proactive] Skipping stale task_done (status=%s).", cur.status)
            continue
        if kind == "task_blocked" and cur.status in ("halted", "paused", "done", "error"):
            logger.debug("[Proactive] Skipping stale task_blocked (status=%s).", cur.status)
            continue
        if kind == "task_error" and cur.status != "error":
            logger.debug("[Proactive] Skipping stale task_error (status=%s).", cur.status)
            continue

        if kind == "task_blocked":
            last_blocked_ts = time.monotonic()

        logger.info("[Proactive] Triggering spoken update for %s", kind)
        try:
            session.generate_reply(
                instructions=instruction,
                tool_choice="none",
                allow_interruptions=allow_interruptions,
            )
        except Exception:
            logger.debug("[Proactive] generate_reply skipped for %s", kind, exc_info=True)
