# Antitype on Windows 10/11 x64 (CPU)

Review build of [dominikbraun/antitype](https://github.com/dominikbraun/antitype),
licensed Apache-2.0. This fork adds Windows adapters; no CUDA or NVIDIA GPU is required.

**Use only an isolated test machine/VM with no company logins, password vaults,
work files, or sensitive applications.** This app sends screen images and voice
to cloud providers and can autonomously type, click, and start programs as your
Windows user. The app blocklist is a best-effort guard, **not a sandbox, DLP,
or a security boundary**. Do not run elevated. Do not use a voice/photo without
the person's permission. Do not install on a company PC without approval.

## Before / After

| Upstream Mac-only | This Windows port |
| --- | --- |
| Apple Silicon MLX TTS/STT required | ElevenLabs cloud cloned voice + faster-whisper **CPU int8** STT |
| Quartz/Cocoa screen/input APIs | MSS/Pillow capture; pynput mouse/Unicode keyboard; Win32 process checks |
| Cmd+Shift+Esc kill switch | **Ctrl+Alt+F10**, registered on an independent OS thread |
| AVFoundation webcam | DirectShow webcam, or an existing photo |
| Mac-specific dependency installation | OS-marked dependencies and Windows/Linux offline CI |

The unit suite tests behavior with injected native backends. A real local
faster-whisper `tiny.en` CPU/int8 warmup/inference smoke over synthetic silence
also passed on the isolated Linux worker (no hosted API or personal audio). A passing Windows
runner proves installation/imports/offline tests, **not** a completed live call
or the physical desktop safety checks below.

## 1. Prerequisites

- Windows 10/11 **x64**, signed into an interactive standard-user desktop.
- Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), internet
  access, and several GB free for dependencies and the STT model. uv manages Python 3.12.
- Camera/photo for your avatar; microphone on your calling device.
- Optional: [FFmpeg](https://ffmpeg.org/download.html) on PATH for webcam capture.
  PowerShell: `winget install --id Gyan.FFmpeg -e`, then reopen the terminal.
  `--image` with an existing photo avoids webcam capture; some image preparation
  options still require FFmpeg.
- Accounts/test keys for LiveKit Cloud, Anam, Anthropic, and ElevenLabs.

PowerShell (until the PR is merged, check out the review branch):

```powershell
git clone https://github.com/rv-industries/antitype-windows.git
cd antitype-windows
git switch feat/windows-port
uv sync --frozen --extra dev
Copy-Item .env.example .env
```

If `uv` is not found, install it from its official instructions and reopen
PowerShell. Do not use the macOS `brew`, Quartz permissions, or MLX setup below
the Windows notice in the original README.

## 2. Keys and identity

Edit `.env` locally in a text editor. It is gitignored. **Never commit keys,
paste them in a chat, include them in screenshots, or attach logs containing
private session URLs.**

| Setting | Purpose |
| --- | --- |
| `LIVEKIT_URL` | Your `wss://...livekit.cloud` project URL |
| `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | LiveKit room/token credentials |
| `ANTHROPIC_API_KEY` | Brain and computer-use requests |
| `ANAM_API_KEY` | Live avatar video |
| `ANAM_AVATAR_ID` or `[avatar].avatar_id` | **Your** Anam avatar ID |
| `ELEVEN_API_KEY` | ElevenLabs speech with access to your voice |
| `ANTITYPE_WEB_TOKEN` (optional) | Strong fixed session token; leave absent for a random per-run token |

Create your cloned voice in ElevenLabs using their consent/verification process.
This port **does not upload a voice recording or create a clone automatically**.
Put the resulting voice ID in `antitype.toml` and acknowledge permission:

```toml
[voice]
provider = "elevenlabs"
api_key_env = "ELEVEN_API_KEY"
voice_id = "YOUR_CONSENTED_VOICE_ID"
voice_consent = true
model = "eleven_turbo_v2_5"
sample_rate = 24000

[stt]
provider = "faster-whisper"
model = "small.en"
language = "en"
cpu_threads = 4
vad_silence_ms = 350
```

These are sections in the existing file: edit them, do not append duplicate
TOML section headers. Reference WAV/transcript files are only for the optional
macOS MLX voice provider, not the default cloud provider.

Set your avatar ID, or create one from a permitted photo:

```powershell
uv run antitype snap-avatar --image C:\TestMedia\my-photo.jpg
# Optional physical webcam (FFmpeg required)
uv run antitype snap-avatar --list-cameras
uv run antitype snap-avatar --camera 0
```

The avatar operation sends your image to Anam. Use only authorized test media.
Provider model names and availability depend on your accounts. The inherited
Anthropic `model = "claude-sonnet-5-5"` and
`computer_toolset = "computer_toolset_20260801"` are **upstream defaults, not
validated endorsements**. Set supported values in `[anthropic]` if your API
rejects them; no model validity is assumed by this port.

## 3. Prepare and run

```powershell
# Downloads the CPU speech model and Silero VAD; no CUDA/MLX required
uv run antitype prefetch
# Configuration checks; does not prove a live provider round trip
uv run antitype onboard
# Cloud speech test: uses quota and sends test text to ElevenLabs
uv run antitype test-voice
# Only on your isolated interactive test desktop
uv run antitype spawn --task "Open Notepad and draft a short coffee-break note"
```

Open the printed local `/stage?...&mic=1` address in your browser to watch/talk.
Allow browser microphone access when prompted. Keep every URL containing `k=`
private: it grants room access.

For a phone, use a private authenticated HTTPS route to the app and open
`/phone?k=<session-token>`. Mobile browsers require HTTPS for microphone access.
Do not publish a public unauthenticated tunnel, open Windows Firewall widely,
or expose the token endpoint to the internet. The web server binds to loopback
by default. The phone joins the LiveKit call; it does not move STT/computer use
off the Windows host.

CPU STT latency depends on the machine. For slower CPUs, use `tiny.en` or
`base.en` at some accuracy cost. Non-English speech: use a multilingual model
such as `small` and the matching `language`. Models download on first use.

## 4. Emergency stop and blocked apps

- **Ctrl+Alt+F10**: immediately latches the desktop halt state from a separate
  Win32 hotkey/message thread, outside the asyncio event loop. Starting a
  hands-enabled session fails closed if the hotkey cannot be registered.
  Losing that listener also halts input. Ctrl+Shift+Esc remains Task Manager.
- A halt is **not resumable**. Stop the process and start a fresh session only
  after investigating. The hotkey stops desktop input/capture, not necessarily
  every cloud connection or already-issued action. Use **Ctrl+C** to end the
  application as well.
- Key/button releases still run after a halt so a drag/modifier is not left
  held. Long typing/drag/held-key operations recheck the halt and app guard.
- `[safety].blocked_apps` accepts case-insensitive executable names with or
  without `.exe`, for example `["1Password.exe", "KeePass.exe"]`.
  Configure your list **before** starting. Add browsers/terminals if you do
  not want the agent using them.
- All input checks the foreground process. Screen capture (including zoom/
  latest-frame calls) is refused if **any inspected visible titled window**
  belongs to a blocked process, even in the background. App-inspection failures
  fail closed. Frames are checked again after capture and not reused from a
  stale cache.
- This cannot cover every app/container/browser tab, race during focus changes,
  notification, renamed process, protected/secure desktop, or content embedded
  in another application. Blocking a password-manager executable does not
  block secrets shown inside a browser. **Close sensitive apps first.**
- Only the **primary display** is captured/controlled. Windows DPI scaling is
  normalized to physical pixels. Mixed-DPI/multi-monitor behavior needs a
  manual check; keep the task entirely on one primary display.
- UAC, the lock/sign-in screen, secure desktops, elevated apps and disconnected
  remote sessions are unsupported. Do not elevate the app to work around this.
- `/api/token` still requires a session bearer token or query `k` and issues
  tokens only for the configured active room. It is not an organization
  identity/authorization layer.

## 5. Tests and review limits

```powershell
uv sync --frozen --extra dev
uv run python -m pytest -q
uv run ruff check antitype tests --select E9,F63,F7,F82
uv run python -m compileall -q antitype
uv build
```

CI runs these on Windows and Linux. The native macOS permission test is skipped
off macOS; old MLX unit tests use stubs, not real model inference. There is no
repository-wide static type-check configuration; syntax checks and focused
runtime tests are provided, not a claimed full type-check pass.

**Not tested without real keys / an authorized interactive Windows desktop:**

- Actual LiveKit token acceptance, phone WebRTC/media, Anam avatar creation/
  video, Anthropic model/toolset compatibility, ElevenLabs account/voice access,
  streaming, cost, quotas, cancellation or end-to-end latency.
- CPU STT on Windows with real microphone speech and VAD accuracy. The
  Linux CPU smoke used only `tiny.en` and synthetic silence, not the default
  `small.en` model or an actual conversation.
- Physical Ctrl+Alt+F10 registration/trigger, collisions with installed software,
  behavior under load, and real blocked-app capture/input rejection.
- Real Windows mouse/Unicode/layout behavior, drags/held-key release, screen
  privacy, DPI coordinates, display changes, camera drivers and FFmpeg capture.
- Sleep/resume, lock/unlock, RDP/reconnect, Task Manager/process termination and
  clean provider teardown.

Before trusting even a test session, start with Notepad and harmless text.
Verify the hotkey while an operation is running, confirm no later input occurs,
then restart and verify a configured blocked app vetoes input and screenshots
(also as a background visible window). Check phone join and each API separately
with test keys. **A real desktop Before/After screenshot/recording is deliberately
not supplied: no authorized live desktop session was run.** See the PR for
reproducible clean-checkout failure versus offline Windows-port test evidence.

## Optional Mac compatibility

The original macOS implementation remains selected on macOS. Choose
`provider = "mlx"` in `[voice]` and `[stt]`, restore the original MLX model IDs,
and supply the original voice WAV/transcript and macOS privacy permissions.
MLX remains Apple-Silicon-only; Windows must not select it. This compatibility
path has not been manually retested on a Mac for this port.
