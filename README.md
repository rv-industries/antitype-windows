> **Windows 10/11 x64 CPU port:** start with [README-WINDOWS.md](README-WINDOWS.md).
> It covers setup, API keys, consented cloud voice, CPU STT, **Ctrl+Alt+F10**,
> blocked applications and untested live-desktop/API paths. Use an isolated test
> machine only. The original Mac-specific instructions below are retained for
> upstream context; they are **not** the Windows setup.

# Antitype

**A live AI clone with your face, voice, and computer.**

Spawn a clone of yourself, give it a task to work on, hand over your computer, and call it from your phone.

https://github.com/user-attachments/assets/04f800ae-2382-404c-a758-7063b24bd3f9

# Features

* **Live avatar:** Antitype uploads a single photo of you to Anam for the live clone video stream
* **Local voice:** Qwen3-TTS runs as a local model on Apple Silicon MLX with your voice
* **Computer use:** The clone uses your mouse and keyboard asynchronously and autonomously
* **Video calls:** Start a video call with the clone from your phone or computer via LiveKit
* **Brain and eyes:** Use Sonnet 5.5 via the Claude API to track tasks and inspect the computer screen
* **Safety and privacy:** Antitype has a kill switch, configrable blocked apps, and token authentication

> Currently available for macOS.

## Prerequisites

- macOS on Apple Silicon + [`uv`](https://docs.astral.sh/uv/) (Python 3.12 auto-managed by `uv`)
- API keys for **LiveKit Cloud**, **Anam**, and **Anthropic**
- Optional, for the `snap-avatar` command: `ffmpeg` (`brew install ffmpeg`)
- For desktop control & kill-switch: enable your Terminal in **System Settings → Privacy & Security** under **Screen & System Audio Recording**, **Accessibility**, and **Input Monitoring**

## Quickstart

```bash
# 1. Install all dependencies (Python 3.12 + voice + LiveKit/Anam/Anthropic + macOS Quartz)
uv sync

# 2. Configure credentials
# 
# Fill in LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, ANTHROPIC_API_KEY, ANAM_API_KEY
# Optionally set [avatar].avatar_id in antitype.toml (or ANAM_AVATAR_ID in .env)
cp .env.example .env

# 3. Add an 8-12s mono 24 kHz declarative voice sample + exact literal transcript:
#    data/voice_ref.wav  and  data/voice_ref.txt

# 4. Pre-download local MLX voice/STT models + Silero VAD
uv run antitype prefetch

# 5. Verify setup, audio format, model cache & macOS permissions
uv run antitype onboard

# 6. Optional: Snap a live webcam photo to create a custom Anam avatar on the fly
uv run antitype snap-avatar --list-cameras
uv run antitype snap-avatar --camera 0

# 7. Benchmark local voice cloning
uv run antitype test-voice

# 8. Spawn the full clone
uv run antitype spawn --task "Open TextEdit and draft a short coffee-break summary"
```

## Interactive Mac & iPhone Setup
- **Interactive Mac Browser (`/stage?mic=1`):** Open `http://127.0.0.1:8787/stage?k=<token>&mic=1` on your Mac to watch the avatar/HUD and talk in one tab using the **Talk (M)** pill (or press `M`), with no HTTPS tunnel required.
- **iPhone Safari (`/phone`):** iOS Safari requires HTTPS for `getUserMedia()`. Expose port `8787` privately to your own devices with `tailscale serve https / http://127.0.0.1:8787` (recommended), or use `cloudflared tunnel --url http://127.0.0.1:8787` (keep the `?k=<token>` URL private and stop the tunnel after your session). Open `<https-url>/phone?k=<token>` and tap **Call Clone**.
- **Other LiveKit Clients:** Any non-agent participant that publishes microphone audio to the active LiveKit room (such as LiveKit Agents Playground or LiveKit SIP) is automatically linked as the active voice caller.

## Safety
- `/api/token` requires the per-session bearer/query token (`?k=<token>` or `ANTITYPE_WEB_TOKEN`) and is locked to the active LiveKit room. Never share tunnel URLs with `?k=` publicly while desktop control is enabled.
- Press **`Cmd+Shift+Esc`** anywhere on macOS to immediately halt all desktop input (runs on an independent Quartz OS thread outside `asyncio`).
- Apps listed in `[safety].blocked_apps` in `antitype.toml` (e.g. `1Password`, `Keychain Access`) are refused automatically for both desktop input and screen capture.
