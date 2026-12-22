"""Fast, GPU-free unit tests for Antitype core runtime modules."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import sys
import threading
import time
import unittest
from unittest import mock

from aiohttp.test_utils import make_mocked_request
from livekit.agents import llm

from antitype.brain.agent import (
    AntitypeAgent,
    DEFAULT_PERSONA,
    _build_proactive_instruction,
    _prune_old_screen_tool_images,
    run_proactive_updates,
)
from antitype.bus import InMemoryTaskBus
from antitype.cli import (
    _build_parser,
    _cmd_onboard,
    _dir_has_model_weights,
    handle_remote_control,
    run_preflight,
)
from antitype.config import load_config, load_dotenv_file
from antitype.hands.worker import (
    ComputerUseWorker,
    _is_search_launcher_hotkey,
    _mark_rolling_cache_breakpoint,
    _prune_old_screenshots,
)
from antitype.web_server import create_web_app


class ConfigTests(unittest.TestCase):
    def test_load_dotenv_preserves_inner_quotes_and_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "# comment",
                        'ANTITYPE_TEST_A="hello"',
                        "ANTITYPE_TEST_B='world'",
                        'ANTITYPE_TEST_C=has"quote',
                        "ANTITYPE_TEST_EXISTING=from_file",
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ, {"ANTITYPE_TEST_EXISTING": "from_env"}, clear=False
            ):
                os.environ.pop("ANTITYPE_TEST_A", None)
                os.environ.pop("ANTITYPE_TEST_B", None)
                os.environ.pop("ANTITYPE_TEST_C", None)
                load_dotenv_file(env_path)
                self.assertEqual(os.environ["ANTITYPE_TEST_A"], "hello")
                self.assertEqual(os.environ["ANTITYPE_TEST_B"], "world")
                self.assertEqual(os.environ["ANTITYPE_TEST_C"], 'has"quote')
                self.assertEqual(os.environ["ANTITYPE_TEST_EXISTING"], "from_env")

    def test_load_config_ignores_unknown_legacy_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "antitype.toml"
            cfg_path.write_text(
                '[avatar]\nprovider = "anam"\navatar_id = "abc"\n'
                '[safety]\nkill_switch = "cmd+shift+escape"\nallow_shell_tool = false\n'
                'blocked_apps = ["1Password"]\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_path, dotenv_path=Path(tmp) / ".missing_env")
            self.assertEqual(cfg.avatar.avatar_id, "abc")
            self.assertEqual(cfg.safety.blocked_apps, ["1Password"])

    def test_load_config_resolves_paths_relative_to_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("ANTITYPE_REL_TEST=ok\n", encoding="utf-8")
            cfg_path = root / "antitype.toml"
            cfg_path.write_text('[stt]\nprovider = "mlx"\n[voice]\nprovider = "mlx"\nref_audio = "data/voice_ref.wav"\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ANTITYPE_REL_TEST", None)
                cfg = load_config(cfg_path)
                self.assertEqual(os.environ.get("ANTITYPE_REL_TEST"), "ok")
                self.assertEqual(cfg.base_dir, root.resolve())
                self.assertEqual(
                    cfg.resolve_path(cfg.voice.ref_audio),
                    root.resolve() / "data/voice_ref.wav",
                )


class TaskBusTests(unittest.IsolatedAsyncioTestCase):
    async def test_state_transitions_and_cross_thread_wakeup(self) -> None:
        bus = InMemoryTaskBus(task="Draft note", status="running")
        received: list[dict] = []

        async def _collect() -> None:
            async for ev in bus.events():
                received.append(ev)
                if ev["kind"] == "task_halted":
                    break

        task = asyncio.create_task(_collect())
        await asyncio.sleep(0.01)

        bus.emit("spawn", {"task": "Draft note"})
        bus.pause()
        self.assertEqual(bus.get_status().status, "paused")
        bus.resume()
        self.assertEqual(bus.get_status().status, "running")
        bus.mark_done("Done: Drafted note")
        self.assertEqual(bus.get_status().status, "done")

        ver = bus.state_version

        def _send_redirect() -> None:
            time.sleep(0.02)
            bus.redirect("Open Safari")

        threading.Thread(target=_send_redirect).start()
        t0 = time.perf_counter()
        new_ver = await bus.wait_for_change(ver, timeout=1.0)
        self.assertGreater(new_ver, ver)
        self.assertLess(time.perf_counter() - t0, 0.25)
        self.assertEqual(bus.pop_redirect(), "Open Safari")
        self.assertEqual(bus.get_status().status, "running")

        threading.Thread(target=bus.halt).start()
        await asyncio.wait_for(task, timeout=1.0)
        self.assertEqual(bus.get_status().status, "halted")
        self.assertEqual([e["kind"] for e in received], ["spawn", "task_done", "task_halted"])

        # Halted state cannot be resumed or emit duplicate task_halted events
        bus.resume()
        self.assertEqual(bus.get_status().status, "halted")

    async def test_mark_failed_is_terminal_and_preserves_halted_state(self) -> None:
        bus = InMemoryTaskBus(task="Open Safari", status="running")
        received: list[dict] = []

        async def _collect() -> None:
            async for ev in bus.events():
                received.append(ev)
                if ev["kind"] == "task_error":
                    break

        task = asyncio.create_task(_collect())
        await asyncio.sleep(0.01)

        bus.mark_failed("Anthropic 529 overloaded")
        bus.mark_failed("duplicate error ignored")
        await asyncio.wait_for(task, timeout=1.0)
        self.assertEqual(bus.get_status().status, "error")
        self.assertIn("529", bus.get_status().last_step)
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["kind"], "task_error")

        # Terminal error rejects pause, resume, and redirect
        bus.pause()
        self.assertEqual(bus.get_status().status, "error")
        bus.resume()
        self.assertEqual(bus.get_status().status, "error")
        bus.redirect("Try again")
        self.assertIsNone(bus.pop_redirect())
        self.assertEqual(bus.get_status().status, "error")

        # Halted bus is never clobbered by a late mark_failed()
        halted_bus = InMemoryTaskBus(task="Open Safari", status="running", last_step="Working")
        halted_bus.halt()
        halted_bus.mark_failed("late error")
        self.assertEqual(halted_bus.get_status().status, "halted")
        self.assertEqual(halted_bus.get_status().last_step, "Working")


class ProactiveUpdateTests(unittest.IsolatedAsyncioTestCase):
    async def test_proactive_updates_done_blocked_halted_and_stale_skip(self) -> None:
        class _FakeSession:
            def __init__(self) -> None:
                self.agent_state = "listening"
                self.user_state = "listening"
                self.calls: list[dict] = []

            def generate_reply(self, **kwargs) -> None:
                self.calls.append(kwargs)

        bus = InMemoryTaskBus(task="Draft note", status="running")
        session = _FakeSession()
        stop_ev = asyncio.Event()
        listener = asyncio.create_task(
            run_proactive_updates(
                bus=bus,
                session=session,
                allow_interruptions=True,
                stop_event=stop_ev,
                idle_wait_timeout_sec=1.0,
                idle_poll_sec=0.01,
                blocked_cooldown_sec=5.0,
            )
        )
        await asyncio.sleep(0.02)

        try:
            # 1. Blocked app triggers once; immediate repeat is suppressed by cooldown
            bus.emit("task_blocked", {"app": "1Password", "detail": "blocked"})
            bus.emit("task_blocked", {"app": "1Password", "detail": "blocked"})
            await asyncio.sleep(0.06)
            self.assertEqual(len(session.calls), 1)
            self.assertIn("1Password", session.calls[0]["instructions"])
            self.assertEqual(session.calls[0]["tool_choice"], "none")

            # 2. task_done while user is speaking waits, and is skipped if user redirects
            session.user_state = "speaking"
            bus.mark_done("Done: Drafted note.")
            await asyncio.sleep(0.04)
            self.assertEqual(len(session.calls), 1)
            bus.redirect("Also open Safari")
            session.user_state = "listening"
            await asyncio.sleep(0.06)
            self.assertEqual(len(session.calls), 1)  # stale task_done skipped

            # 3. Clean task_done when idle announces naturally
            bus.pop_redirect()
            bus.mark_done("Done: Opened Safari.")
            await asyncio.sleep(0.06)
            self.assertEqual(len(session.calls), 2)
            self.assertIn("Opened Safari.", session.calls[1]["instructions"])

            # 4. Duplicate halt() only emits/announces once
            bus.halt()
            bus.halt()
            await asyncio.sleep(0.06)
            self.assertEqual(len(session.calls), 3)
            self.assertIn("kill-switch", session.calls[2]["instructions"])

            # 5. task_error announces cleanly on a non-halted bus
            bus2 = InMemoryTaskBus(task="Draft note", status="running")
            stop_ev2 = asyncio.Event()
            listener2 = asyncio.create_task(
                run_proactive_updates(
                    bus=bus2,
                    session=session,
                    allow_interruptions=True,
                    stop_event=stop_ev2,
                    idle_wait_timeout_sec=1.0,
                    idle_poll_sec=0.01,
                )
            )
            await asyncio.sleep(0.02)
            try:
                bus2.mark_failed("API timeout")
                await asyncio.sleep(0.06)
                self.assertEqual(len(session.calls), 4)
                self.assertIn("API timeout", session.calls[3]["instructions"])
            finally:
                stop_ev2.set()
                listener2.cancel()
                await asyncio.gather(listener2, return_exceptions=True)
        finally:
            stop_ev.set()
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)


class BrainAndWorkerTests(unittest.TestCase):
    def test_prune_old_screen_tool_images(self) -> None:
        ctx = llm.ChatContext()
        payload = json.dumps(
            [
                {"type": "text", "text": "Active app: Safari"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAA"},
                },
            ]
        )
        ctx.items.append(
            llm.FunctionCallOutput(
                call_id="c1", name="look_at_screen", output=payload, is_error=False
            )
        )
        _prune_old_screen_tool_images(ctx)
        out = json.loads(ctx.items[0].output)
        self.assertEqual(out[0]["text"], "Active app: Safari")
        self.assertEqual(out[1]["type"], "text")
        self.assertIn("omitted", out[1]["text"])

    def test_brain_agent_omits_redundant_get_task_status_tool(self) -> None:
        agent = AntitypeAgent(bus=InMemoryTaskBus(task="t"))
        self.assertFalse(hasattr(agent, "get_task_status"))

    def test_brain_prompts_and_tools_avoid_internal_worker_or_queue_jargon(self) -> None:
        bus = InMemoryTaskBus(task="Draft note", status="running", last_step="Typing note")
        agent = AntitypeAgent(bus=bus)

        # Tool descriptions and return values should never expose worker/queue/redirect jargon
        forbidden = ("worker", "queue", "queued", "redirect")
        for tool in agent.tools:
            info = getattr(tool, "info", None)
            desc = (getattr(info, "description", "") or "").lower()
            for word in forbidden:
                self.assertNotIn(word, desc, f"Tool description leaked {word!r}: {desc}")

        outputs = asyncio.run(self._collect_brain_tool_outputs(agent, bus))
        for out in outputs:
            low = out.lower()
            for word in forbidden:
                self.assertNotIn(word, low, f"Tool/snapshot output leaked {word!r}: {out}")

        # Proactive instructions should use first-person framing and avoid worker/queue/terminal jargon
        proactive_cases = [
            _build_proactive_instruction("task_done", {"summary": "Done: Drafted note."}),
            _build_proactive_instruction("task_done", {"summary": "Typing note", "reason": "max_steps"}),
            _build_proactive_instruction("task_blocked", {"app": "1Password"}),
            _build_proactive_instruction("task_halted", {}),
            _build_proactive_instruction("task_error", {"detail": "API timeout"}),
        ]
        for instr in proactive_cases:
            self.assertIsNotNone(instr)
            low = instr.lower()  # type: ignore[union-attr]
            self.assertIn("first person", low)
            for word in ("worker", "queue", "terminal"):
                self.assertNotIn(word, low, f"Proactive instruction leaked {word!r}: {instr}")

        # Keep data/persona.md in sync with DEFAULT_PERSONA
        persona_file = Path("data/persona.md")
        from antitype.brain.agent import load_persona
        if persona_file.is_file():
            self.assertTrue(load_persona(persona_file))
        else:
            self.assertEqual(load_persona(persona_file), DEFAULT_PERSONA)

    async def _collect_brain_tool_outputs(
        self, agent: AntitypeAgent, bus: InMemoryTaskBus
    ) -> list[str]:
        results = [
            await agent.look_at_screen(),
            await agent.redirect_task("Open Safari"),
            await agent.pause_task(),
            await agent.resume_task(),
            await agent.resume_task(),
        ]
        ctx = llm.ChatContext()
        await agent.on_user_turn_completed(ctx, llm.ChatMessage(role="user", content=["status?"]))
        for item in ctx.items:
            if isinstance(item, llm.ChatMessage):
                results.append(item.text_content or "")
        bus.halt()
        results.append(await agent.redirect_task("Ignored"))
        results.append(await agent.pause_task())
        return results

    def test_worker_batched_screenshot_pruning_and_cache_breakpoint(self) -> None:
        msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Task"}]}]
        for i in range(6):
            msgs.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": f"t{i}"},
                        {"type": "text", "text": f"step {i}"},
                    ],
                }
            )
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": f"id{i}",
                            "content": [{"type": "image", "source": {"data": f"img{i}"}}],
                        }
                    ],
                }
            )

        def _count_images() -> int:
            return sum(
                1
                for m in msgs
                if m["role"] == "user"
                for b in m["content"]
                if isinstance(b, dict) and b.get("type") == "tool_result"
                for s in b["content"]
                if isinstance(s, dict) and s.get("type") == "image"
            )

        _prune_old_screenshots(msgs, keep_last=3, prune_above=6)
        self.assertEqual(_count_images(), 6)

        msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": "t6"}]})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "id6",
                        "content": [{"type": "image", "source": {"data": "img6"}}],
                    }
                ],
            }
        )
        _prune_old_screenshots(msgs, keep_last=3, prune_above=6)
        self.assertEqual(_count_images(), 3)

        # Assistant thinking blocks after mutated prefix must be stripped
        self.assertFalse(
            any(
                b.get("type") == "thinking"
                for b in msgs[-2]["content"]
                if isinstance(b, dict)
            )
        )

        _mark_rolling_cache_breakpoint(msgs)
        _mark_rolling_cache_breakpoint(msgs)
        cc_blocks = [
            b
            for m in msgs
            if m["role"] == "user"
            for b in m["content"]
            if isinstance(b, dict) and "cache_control" in b
        ]
        self.assertEqual(len(cc_blocks), 1)
        self.assertIn("cache_control", msgs[-1]["content"][-1])

    def test_search_launcher_hotkey_only_matches_spotlight(self) -> None:
        self.assertTrue(_is_search_launcher_hotkey("key", {"text": "cmd+space"}))
        self.assertTrue(_is_search_launcher_hotkey("key", {"text": "option+space"}))
        self.assertFalse(_is_search_launcher_hotkey("key", {"text": "cmd+l"}))
        self.assertFalse(_is_search_launcher_hotkey("key", {"text": "cmd+k"}))


class WebServerAuthTests(unittest.IsolatedAsyncioTestCase):
    async def test_api_token_requires_auth_and_locks_room(self) -> None:
        cfg = load_config(Path("antitype.toml"), dotenv_path=Path(".nonexistent_env"))
        app = create_web_app(cfg, default_room="locked-room-123", auth_token="secret-tok")

        token_route = next(
            r for r in app.router.routes() if r.resource and r.resource.canonical == "/api/token"
        )
        handler = token_route.handler

        env = {
            "LIVEKIT_URL": "wss://example.livekit.cloud",
            "LIVEKIT_API_KEY": "devkey",
            "LIVEKIT_API_SECRET": "secret_key_that_is_long_enough_for_hs256_signing",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            r_unauth = await handler(make_mocked_request("GET", "/api/token?role=stage"))
            self.assertEqual(r_unauth.status, 401)

            r_bad = await handler(make_mocked_request("GET", "/api/token?role=stage&k=wrong"))
            self.assertEqual(r_bad.status, 401)

            r_ok = await handler(
                make_mocked_request(
                    "GET",
                    "/api/token?role=phone&room=attacker-room",
                    headers={"Authorization": "Bearer secret-tok"},
                )
            )
            self.assertEqual(r_ok.status, 200)
            body = json.loads(r_ok.body)
            self.assertEqual(body["room"], "locked-room-123")
            self.assertTrue(body["identity"].startswith("phone-"))
            self.assertIn("token", body)

            r_query_ok = await handler(
                make_mocked_request("GET", "/api/token?role=stage&k=secret-tok")
            )
            self.assertEqual(r_query_ok.status, 200)
            stage_body = json.loads(r_query_ok.body)
            self.assertTrue(stage_body["identity"].startswith("stage-"))

            import base64

            def _jwt_claims(tok: str) -> dict:
                payload = tok.split(".")[1]
                payload += "=" * (-len(payload) % 4)
                return json.loads(base64.urlsafe_b64decode(payload))

            # Plain /stage stays strictly watch-only for OBS
            self.assertFalse(_jwt_claims(stage_body["token"])["video"]["canPublish"])

            # /stage?mic=1 opts into publishing mic audio
            r_stage_mic = await handler(
                make_mocked_request("GET", "/api/token?role=stage&mic=1&k=secret-tok")
            )
            self.assertEqual(r_stage_mic.status, 200)
            stage_mic_body = json.loads(r_stage_mic.body)
            self.assertTrue(_jwt_claims(stage_mic_body["token"])["video"]["canPublish"])


class RemoteControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_remote_pause_resume_halt_and_sender_auth(self) -> None:
        class _FakeDesktop:
            def __init__(self) -> None:
                self.halt_calls = 0

            def halt(self) -> None:
                self.halt_calls += 1

        bus = InMemoryTaskBus(task="Draft note", status="running")
        desktop = _FakeDesktop()
        events: list[dict] = []

        async def _collect() -> None:
            async for ev in bus.events():
                events.append(ev)

        collector = asyncio.create_task(_collect())
        await asyncio.sleep(0.01)

        try:
            # Unauthorized senders & malformed payloads are ignored
            self.assertIsNone(
                handle_remote_control(
                    b'{"action":"halt"}',
                    sender_identity="anam-avatar-agent",
                    bus=bus,
                    desktop=desktop,
                )
            )
            self.assertIsNone(
                handle_remote_control(
                    b'{"action":"halt"}',
                    sender_identity="agent-123",
                    bus=bus,
                    desktop=desktop,
                )
            )
            self.assertIsNone(
                handle_remote_control(
                    b"not-json",
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                )
            )
            self.assertEqual(desktop.halt_calls, 0)
            self.assertEqual(bus.get_status().status, "running")

            # Pause -> Resume from authenticated phone participant
            self.assertEqual(
                handle_remote_control(
                    b'{"action":"pause"}',
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                ),
                "paused",
            )
            self.assertEqual(bus.get_status().status, "paused")
            self.assertEqual(
                handle_remote_control(
                    b'{"action":"resume"}',
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                ),
                "resumed",
            )
            self.assertEqual(bus.get_status().status, "running")

            # Pause is ignored while worker is standing by in "done"
            bus.mark_done("Done: Drafted note.")
            self.assertIsNone(
                handle_remote_control(
                    b'{"action":"pause"}',
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                )
            )
            self.assertEqual(bus.get_status().status, "done")

            # Halt transitions once; duplicate halt still calls desktop.halt() but emits no 2nd event
            self.assertEqual(
                handle_remote_control(
                    b'{"action":"halt"}',
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                ),
                "halted",
            )
            self.assertEqual(
                handle_remote_control(
                    b'{"action":"halt"}',
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                ),
                None,
            )
            self.assertEqual(desktop.halt_calls, 2)
            self.assertEqual(bus.get_status().status, "halted")

            # Cannot resume after halt
            self.assertIsNone(
                handle_remote_control(
                    b'{"action":"resume"}',
                    sender_identity="phone-abc",
                    bus=bus,
                    desktop=desktop,
                )
            )

            # Remote pause/resume are ignored when worker is in terminal error state
            err_bus = InMemoryTaskBus(task="Broken", status="running")
            err_bus.mark_failed("boom")
            self.assertIsNone(
                handle_remote_control(
                    b'{"action":"pause"}',
                    sender_identity="phone-abc",
                    bus=err_bus,
                    desktop=desktop,
                )
            )
            self.assertEqual(err_bus.get_status().status, "error")
            await asyncio.sleep(0.03)
            self.assertEqual(
                [e["kind"] for e in events],
                ["task_paused", "task_resumed", "task_done", "task_halted"],
            )
        finally:
            collector.cancel()
            await asyncio.gather(collector, return_exceptions=True)


class WorkerResilienceTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_retry_and_fatal_error_sets_bus_error(self) -> None:
        import anthropic
        import httpx2 as httpx

        class _FakeDesktop:
            is_halted = False

            def screenshot(self) -> tuple[bytes, float]:
                return (b"\xff\xd8\xff\xd9", 2.0)

            def active_app(self) -> str:
                return "Finder"

        cfg = load_config(Path("antitype.toml"), dotenv_path=Path(".nonexistent_env"))
        bus = InMemoryTaskBus(task="Test task", status="running")

        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False):
            worker = ComputerUseWorker(cfg=cfg.anthropic, desktop=_FakeDesktop(), bus=bus)

        # SDK-level retries must be disabled so ComputerUseWorker owns backoff & halt checks
        self.assertEqual(worker._client.max_retries, 0)

        calls = 0

        async def _flaky_create(**_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                resp = httpx.Response(529, request=req)
                raise anthropic.APIStatusError("overloaded", response=resp, body=None)
            block = mock.Mock(type="text", text="Finished cleanly.")
            return mock.Mock(content=[block])

        worker._client.messages.create = _flaky_create  # type: ignore[method-assign]
        with mock.patch.object(bus, "wait_for_change", new=mock.AsyncMock(return_value=1)):
            await worker.run(max_steps=3, stay_alive_for_redirects=False)

        self.assertEqual(calls, 2)
        self.assertEqual(bus.get_status().status, "done")

        # Halt during retry backoff aborts immediately without a second API call or "error" status
        bus_halt = InMemoryTaskBus(task="Halt during backoff", status="running")
        halt_desktop = _FakeDesktop()
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False):
            worker_halt = ComputerUseWorker(cfg=cfg.anthropic, desktop=halt_desktop, bus=bus_halt)

        halt_calls = 0

        async def _rate_limited_then_halt(**_kwargs):
            nonlocal halt_calls
            halt_calls += 1
            req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            resp = httpx.Response(429, request=req)
            raise anthropic.APIStatusError("rate limited", response=resp, body=None)

        async def _trigger_halt_while_sleeping(_ver: int, *, timeout: float | None = None) -> int:
            halt_desktop.is_halted = True
            bus_halt.halt()
            return bus_halt.state_version

        worker_halt._client.messages.create = _rate_limited_then_halt  # type: ignore[method-assign]
        with mock.patch.object(bus_halt, "wait_for_change", side_effect=_trigger_halt_while_sleeping):
            await worker_halt.run(max_steps=3, stay_alive_for_redirects=False)

        self.assertEqual(halt_calls, 1)
        self.assertEqual(bus_halt.get_status().status, "halted")

        # Brain tools reject mutations on terminal error bus
        bus_err = InMemoryTaskBus(task="Fail task", status="running")
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False):
            worker2 = ComputerUseWorker(cfg=cfg.anthropic, desktop=_FakeDesktop(), bus=bus_err)

        async def _fatal_create(**_kwargs):
            raise RuntimeError("invalid model")

        worker2._client.messages.create = _fatal_create  # type: ignore[method-assign]
        await worker2.run(max_steps=3, stay_alive_for_redirects=False)
        self.assertEqual(bus_err.get_status().status, "error")
        self.assertIn("invalid model", bus_err.get_status().last_step)

        agent = AntitypeAgent(bus=bus_err)
        self.assertIn("error", (await agent.redirect_task("Try again")).lower())
        self.assertIn("error", (await agent.pause_task()).lower())
        self.assertIn("error", (await agent.resume_task()).lower())
        self.assertEqual(bus_err.get_status().status, "error")


class PreflightAndOnboardTests(unittest.TestCase):
    def test_preflight_and_onboard_report_missing_requirements_and_exit_nonzero(self) -> None:
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "antitype.toml"
            cfg_path.write_text(
                '[avatar]\navatar_id = "avatar-123"\n'
                '[stt]\nprovider = "mlx"\n[voice]\nprovider = "mlx"\nref_audio = "data/voice_ref.wav"\nref_text_path = "data/voice_ref.txt"\n',
                encoding="utf-8",
            )
            env_clear = {
                "LIVEKIT_URL": "",
                "LIVEKIT_API_KEY": "",
                "LIVEKIT_API_SECRET": "",
                "ANTHROPIC_API_KEY": "",
                "ANAM_API_KEY": "",
                "ANAM_AVATAR_ID": "",
            }
            with (
                mock.patch.dict(os.environ, env_clear, clear=False),
                mock.patch("antitype.cli._is_hf_model_cached", return_value=True),
                mock.patch("antitype.cli.sys.platform", "darwin"),
                mock.patch("antitype.cli.platform.machine", return_value="arm64"),
            ):
                cfg = load_config(cfg_path, dotenv_path=root / ".missing_env")
                errors, _warnings = run_preflight(cfg, no_hands=True)
                self.assertGreaterEqual(len(errors), 6)
                self.assertEqual(_cmd_onboard(config_path=cfg_path), 1)

                # Populate required voice files + env vars -> preflight & onboard pass
                data_dir = root / "data"
                data_dir.mkdir(parents=True, exist_ok=True)
                sf.write(data_dir / "voice_ref.wav", np.zeros(24000 * 5, dtype=np.float32), 24000)
                (data_dir / "voice_ref.txt").write_text("Hello world.", encoding="utf-8")

                env_ok = {
                    "LIVEKIT_URL": "wss://example.livekit.cloud",
                    "LIVEKIT_API_KEY": "k",
                    "LIVEKIT_API_SECRET": "s",
                    "ANTHROPIC_API_KEY": "a",
                    "ANAM_API_KEY": "n",
                }
                with mock.patch.dict(os.environ, env_ok, clear=False):
                    errors_ok, _ = run_preflight(cfg, no_hands=True)
                    self.assertEqual(errors_ok, [])
                    self.assertEqual(_cmd_onboard(config_path=cfg_path), 0)

    def test_dir_has_model_weights_detects_missing_weights_and_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Only config.json, no weights -> False
            (d / "config.json").write_text("{}", encoding="utf-8")
            self.assertFalse(_dir_has_model_weights(d))

            # Sharded index pointing to missing shard -> False
            (d / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "part-001.safetensors", "b": "part-002.safetensors"}}),
                encoding="utf-8",
            )
            (d / "part-001.safetensors").write_bytes(b"1")
            self.assertFalse(_dir_has_model_weights(d))

            # All referenced shards present -> True
            (d / "part-002.safetensors").write_bytes(b"2")
            self.assertTrue(_dir_has_model_weights(d))

            # Single-file safetensors without index -> True
            (d / "model.safetensors.index.json").unlink()
            self.assertTrue(_dir_has_model_weights(d))

    def test_cli_accepts_config_before_and_after_subcommand(self) -> None:
        parser = _build_parser()
        a1 = parser.parse_args(["--config", "/tmp/a.toml", "onboard"])
        a2 = parser.parse_args(["onboard", "--config", "/tmp/b.toml"])
        a3 = parser.parse_args(["spawn", "--config", "/tmp/c.toml", "--task", "hi"])
        self.assertEqual(getattr(a1, "config", None), Path("/tmp/a.toml"))
        self.assertEqual(getattr(a2, "config", None), Path("/tmp/b.toml"))
        self.assertEqual(getattr(a3, "config", None), Path("/tmp/c.toml"))

    @unittest.skipUnless(sys.platform == "darwin", "macOS native permission API")
    def test_permission_status_uses_cg_preflight_listen_event_access(self) -> None:
        from antitype.hands.desktop import MacDesktopController

        with (
            mock.patch("antitype.hands.mac_desktop.ApplicationServices.AXIsProcessTrusted", return_value=False),
            mock.patch("antitype.hands.mac_desktop.Quartz.CGPreflightScreenCaptureAccess", return_value=True),
            mock.patch("antitype.hands.mac_desktop.Quartz.CGPreflightListenEventAccess", return_value=False),
        ):
            self.assertEqual(
                MacDesktopController.permission_status(),
                {"accessibility": False, "screen_recording": True, "input_monitoring": False},
            )

    def test_voice_clone_mode_defaults_to_icl_and_preflight_checks_icl_transcript(self) -> None:
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            sf.write(data_dir / "voice_ref.wav", np.zeros(24000 * 5, dtype=np.float32), 24000)

            cfg_default = root / "default.toml"
            cfg_default.write_text(
                '[avatar]\navatar_id = "avatar-123"\n'
                '[stt]\nprovider = "mlx"\n[voice]\nprovider = "mlx"\nref_audio = "data/voice_ref.wav"\nref_text_path = "data/voice_ref.txt"\n',
                encoding="utf-8",
            )
            cfg_xvec = root / "xvec.toml"
            cfg_xvec.write_text(
                '[avatar]\navatar_id = "avatar-123"\n'
                '[stt]\nprovider = "mlx"\n[voice]\nprovider = "mlx"\nclone_mode = "x_vector"\nref_audio = "data/voice_ref.wav"\nref_text_path = "data/voice_ref.txt"\n',
                encoding="utf-8",
            )
            env_ok = {
                "LIVEKIT_URL": "wss://example.livekit.cloud",
                "LIVEKIT_API_KEY": "k",
                "LIVEKIT_API_SECRET": "s",
                "ANTHROPIC_API_KEY": "a",
                "ANAM_API_KEY": "n",
            }
            with (
                mock.patch.dict(os.environ, env_ok, clear=False),
                mock.patch("antitype.cli._is_hf_model_cached", return_value=True),
                mock.patch("antitype.cli.sys.platform", "darwin"),
                mock.patch("antitype.cli.platform.machine", return_value="arm64"),
            ):
                loaded_default = load_config(cfg_default, dotenv_path=root / ".missing_env")
                self.assertEqual(loaded_default.voice.clone_mode, "icl")
                errs_icl, _ = run_preflight(loaded_default, no_hands=True)
                self.assertTrue(any("transcript" in e.lower() for e in errs_icl))

                loaded_xvec = load_config(cfg_xvec, dotenv_path=root / ".missing_env")
                self.assertEqual(loaded_xvec.voice.clone_mode, "x_vector")
                errs_xvec, _ = run_preflight(loaded_xvec, no_hands=True)
                self.assertEqual(errs_xvec, [])

    def test_qwen_synthesizer_icl_guard_retries_drifted_prefill_and_stops_trailing_silence(self) -> None:
        import importlib
        import sys
        import types
        import numpy as np
        import soundfile as sf

        fake_mx = types.ModuleType("mlx.core")
        fake_mx.array = lambda arr, dtype=None: np.asarray(arr, dtype=np.float32)
        fake_mx.eval = lambda *_a, **_kw: None

        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = fake_mx

        class _FakeDecoder:
            def __init__(self) -> None:
                self.resets = 0

            def reset_streaming_state(self) -> None:
                self.resets += 1

        class _FakeModel:
            def __init__(self) -> None:
                self.calls: list[dict] = []
                self.speaker_encoder = object()
                self.speech_tokenizer = types.SimpleNamespace(decoder=_FakeDecoder())

            def extract_speaker_embedding(self, audio, sr: int = 24000):
                arr = np.asarray(audio, dtype=np.float32)
                # Reference audio (~0.2) and locked retry (~0.25) -> [1, 0];
                # drifted attempt (~0.8) -> [0, 1] (cosine sim 0.0 -> triggers retry).
                if float(np.mean(np.abs(arr))) > 0.5:
                    return np.array([[0.0, 1.0]], dtype=np.float32)
                return np.array([[1.0, 0.0]], dtype=np.float32)

            def generate(self, **kwargs):
                self.calls.append(kwargs)
                idx = len(self.calls)
                if idx == 1:
                    # warmup
                    yield types.SimpleNamespace(
                        audio=np.full(4800, 0.25, dtype=np.float32), is_final_chunk=True
                    )
                    return
                if idx == 2:
                    # Attempt 1: drifted speaker prefill (>= 0.65s) followed by more chunks
                    yield types.SimpleNamespace(
                        audio=np.full(16000, 0.8, dtype=np.float32), is_final_chunk=False
                    )
                    yield types.SimpleNamespace(
                        audio=np.full(16000, 0.8, dtype=np.float32), is_final_chunk=True
                    )
                    return
                # Attempt 2: speaker-locked prefill followed by >1.5s trailing silence
                yield types.SimpleNamespace(
                    audio=np.full(16000, 0.25, dtype=np.float32), is_final_chunk=False
                )
                for _ in range(10):
                    yield types.SimpleNamespace(
                        audio=np.zeros(9600, dtype=np.float32), is_final_chunk=False
                    )

        fake_model = _FakeModel()
        fake_utils = types.ModuleType("mlx_audio.tts.utils")
        fake_utils.load_model = lambda _model_id: fake_model

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(
                sys.modules,
                {
                    "mlx": fake_mlx,
                    "mlx.core": fake_mx,
                    "mlx_audio": types.ModuleType("mlx_audio"),
                    "mlx_audio.tts": types.ModuleType("mlx_audio.tts"),
                    "mlx_audio.tts.utils": fake_utils,
                },
            ),
        ):
            sys.modules.pop("antitype.voice.qwen_tts", None)
            qwen_mod = importlib.import_module("antitype.voice.qwen_tts")
            wav_path = Path(tmp) / "voice_ref.wav"
            sf.write(wav_path, np.full(24000, 0.2, dtype=np.float32), 24000)

            synth = qwen_mod.QwenVoiceSynthesizer(
                model_id="fake/model",
                ref_audio_path=wav_path,
                ref_text="Reference transcript.",
            )
            self.assertEqual(synth.clone_mode, "icl")
            self.assertEqual(synth._effective_ref_text, "Reference transcript.")

            synth.warmup()
            self.assertEqual(fake_model.calls[0]["ref_text"], "Reference transcript.")
            self.assertEqual(fake_model.calls[0]["lang_code"], "auto")
            self.assertEqual(fake_model.calls[0]["split_pattern"], "")

            chunks = list(synth.stream_pcm("Sure,\nI'll fix that right away."))
            self.assertEqual(len(fake_model.calls), 3)  # warmup + drifted attempt 1 + locked attempt 2
            self.assertEqual(fake_model.calls[1]["text"], "Sure, I'll fix that right away.")
            self.assertEqual(fake_model.calls[2]["text"], "Sure, I'll fix that right away.")
            self.assertGreater(fake_model.calls[2]["temperature"], fake_model.calls[1]["temperature"])
            self.assertGreaterEqual(len(chunks), 1)
            self.assertLess(len(chunks), 8)  # stopped early by trailing-silence watchdog
            # First yielded audio must come from attempt 2 (~0.25 amplitude), never drifted attempt 1 (~0.8)
            first_pcm = np.frombuffer(chunks[0], dtype="<i2").astype(np.float32) / 32768.0
            self.assertLess(float(np.mean(np.abs(first_pcm))), 0.4)
            # Decoder reset once for rejected prefill + once for trailing silence stop
            self.assertEqual(fake_model.speech_tokenizer.decoder.resets, 2)

            # Explicit x_vector mode omits ref_text even without a transcript file
            xvec_synth = qwen_mod.QwenVoiceSynthesizer(
                model_id="fake/model",
                ref_audio_path=wav_path,
                ref_text="",
                clone_mode="x_vector",
            )
            self.assertIsNone(xvec_synth._effective_ref_text)
            sys.modules.pop("antitype.voice.qwen_tts", None)

    def test_snap_avatar_preserve_cli_and_png_formatting(self) -> None:
        import shutil
        from antitype.avatar_snap import (
            PRESERVE_IMAGE_SIZE,
            _probe_image_dimensions,
            create_anam_avatar,
            prepare_preserve_image,
        )
        from antitype.cli import _build_anam_persona_config, _build_parser

        parser = _build_parser()
        args = parser.parse_args(
            ["snap-avatar", "--image", "foo.png", "--preserve", "--trim", "16", "--preview-only"]
        )
        self.assertTrue(args.preserve)
        self.assertEqual(args.trim, 16)
        self.assertTrue(args.preview_only)

        wider_args = parser.parse_args(
            ["snap-avatar", "--image", "foo.png", "--wider-percent", "30"]
        )
        self.assertFalse(wider_args.preserve)
        self.assertEqual(wider_args.wider_percent, 30)

        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "dummy.jpg"
            dummy.write_bytes(b"\xff\xd8\xff\xd9")
            with self.assertRaises(ValueError):
                create_anam_avatar(
                    dummy, api_key="k", image_processing="preserve", wider_percent=20
                )
            with self.assertRaises(ValueError):
                create_anam_avatar(
                    dummy, api_key="k", image_processing="auto", wider_percent=45
                )

            cfg_path = Path(tmp) / "antitype.toml"
            cfg_path.write_text(
                '[avatar]\navatar_id = "av-1"\navatar_model = "cara-4.1-express"\n'
                'expressivity = 0.35\ncustom_style_prompt = "Stay steady."\n',
                encoding="utf-8",
            )
            loaded = load_config(cfg_path, dotenv_path=Path(tmp) / ".missing")
            persona = _build_anam_persona_config(loaded, avatar_id="av-1")
            self.assertEqual(persona.avatarId, "av-1")
            self.assertEqual(persona.avatarModel, "cara-4.1-express")
            self.assertIsNotNone(persona.directorNotes)
            self.assertEqual(persona.directorNotes.expressivity, 0.35)
            self.assertEqual(persona.directorNotes.customStylePrompt, "Stay steady.")
            self.assertIsNone(persona.directorNotes.presetStyle)

        src = Path("data/avatar_snap.jpg")
        if src.is_file() and shutil.which("ffmpeg"):
            import struct

            with tempfile.TemporaryDirectory() as tmp:
                out = prepare_preserve_image(src, Path(tmp) / "out.png", trim=16)
                self.assertEqual(_probe_image_dimensions(out), (PRESERVE_IMAGE_SIZE, PRESERVE_IMAGE_SIZE))
                self.assertLessEqual(out.stat().st_size, 4_500_000)
                raw = out.read_bytes()
                pos = 8
                chunk_types: set[bytes] = set()
                while pos + 8 <= len(raw):
                    length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
                    chunk_types.add(ctype)
                    pos += 12 + length
                self.assertTrue({b"IHDR", b"IDAT", b"IEND"}.issubset(chunk_types))
                self.assertFalse(chunk_types & {b"eXIf", b"tEXt", b"iTXt", b"zTXt"})


if __name__ == "__main__":
    unittest.main()
