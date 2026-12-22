"""Typed loader for antitype.toml and .env secrets."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import logging
import os
from pathlib import Path
import tomllib
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


@dataclass(frozen=True)
class LiveKitConfig:
    url_env: str = "LIVEKIT_URL"
    api_key_env: str = "LIVEKIT_API_KEY"
    api_secret_env: str = "LIVEKIT_API_SECRET"
    room_name: str = "antitype-demo"


@dataclass(frozen=True)
class AnthropicConfig:
    api_key_env: str = "ANTHROPIC_API_KEY"
    model: str = "claude-sonnet-5-5"
    brain_effort: str = "low"
    hands_effort: str = "medium"
    computer_toolset: str = "computer_toolset_20260801"


@dataclass(frozen=True)
class VoiceConfig:
    provider: str = "elevenlabs"
    model: str = "eleven_turbo_v2_5"
    api_key_env: str = "ELEVEN_API_KEY"
    voice_id: str = ""
    voice_consent: bool = False
    ref_audio: str = "data/voice_ref.wav"
    ref_text_path: str = "data/voice_ref.txt"
    clone_mode: str = "icl"
    streaming_interval: float = 0.32
    sample_rate: int = 24000
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        if self.provider not in {"elevenlabs", "mlx"}:
            raise ValueError("[voice].provider must be 'elevenlabs' or 'mlx'")
        if type(self.voice_consent) is not bool:
            raise ValueError("[voice].voice_consent must be a TOML boolean")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("[voice].model must be a nonempty string")
        if not isinstance(self.voice_id, str) or not isinstance(self.api_key_env, str):
            raise ValueError("[voice].voice_id and api_key_env must be strings")


@dataclass(frozen=True)
class SttConfig:
    provider: str = "faster-whisper"
    model: str = "small.en"
    language: str = "en"
    cpu_threads: int = 4
    vad_silence_ms: int = 350

    def __post_init__(self) -> None:
        if self.provider not in {"faster-whisper", "mlx"}:
            raise ValueError("[stt].provider must be 'faster-whisper' or 'mlx'")
        if type(self.cpu_threads) is not int or self.cpu_threads < 1:
            raise ValueError("[stt].cpu_threads must be a positive integer")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("[stt].model must be a nonempty string")
        if not isinstance(self.language, str):
            raise ValueError("[stt].language must be a string (empty for auto-detect)")
        if type(self.vad_silence_ms) is not int or self.vad_silence_ms < 0:
            raise ValueError("[stt].vad_silence_ms must be a nonnegative integer")


@dataclass(frozen=True)
class AvatarConfig:
    api_key_env: str = "ANAM_API_KEY"
    avatar_id: str = ""
    avatar_model: str = "cara-4.1-express"
    expressivity: float | None = None
    preset_style: str = ""
    custom_style_prompt: str = ""
    resume_false_interruption: bool = False
    allow_interruptions: bool = True


@dataclass(frozen=True)
class UiConfig:
    hologram_ambient_interval_sec: float = 5.0
    body_masked_scan: bool = True
    show_hud: bool = True


@dataclass(frozen=True)
class SafetyConfig:
    blocked_apps: list[str] = field(default_factory=lambda: ["1Password", "KeePass", "KeePassXC", "CredentialUIBroker", "Keychain Access"])


@dataclass(frozen=True)
class AntitypeConfig:
    livekit: LiveKitConfig
    anthropic: AnthropicConfig
    voice: VoiceConfig
    stt: SttConfig
    avatar: AvatarConfig
    ui: UiConfig
    safety: SafetyConfig
    base_dir: Path = field(default_factory=lambda: Path.cwd())
    config_path: Path = field(default_factory=lambda: Path("antitype.toml"))

    def resolve_path(self, raw: str | Path) -> Path:
        p = Path(raw).expanduser()
        if p.is_absolute():
            return p
        return self.base_dir / p


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_config_path(path: Path | None = None) -> Path:
    """Locate antitype.toml via explicit flag, env var, CWD, or repo-root fallback."""
    if path is not None:
        return path.expanduser()
    env_cfg = os.environ.get("ANTITYPE_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser()
    env_home = os.environ.get("ANTITYPE_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser() / "antitype.toml"
    cwd_cfg = Path("antitype.toml")
    if cwd_cfg.is_file():
        return cwd_cfg
    repo_cfg = _repo_root() / "antitype.toml"
    if repo_cfg.is_file():
        return repo_cfg
    return cwd_cfg


def _build_section(cls: type[_T], section: str, values: dict[str, Any]) -> _T:
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(values) - known
    if unknown:
        logger.warning(
            "Ignoring unknown config keys in [%s]: %s",
            section,
            ", ".join(sorted(unknown)),
        )
    return cls(**{k: v for k, v in values.items() if k in known})


def load_dotenv_file(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from .env without overriding existing environment variables."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def resolve_env(env_name: str, *, required: bool = True) -> str:
    value = os.environ.get(env_name, "").strip()
    if required and not value:
        raise RuntimeError(
            f"Missing required environment variable {env_name!r}. "
            "Set it in your shell or in .env (see .env.example)."
        )
    return value


def load_config(
    path: Path | None = None,
    *,
    dotenv_path: Path | None = None,
) -> AntitypeConfig:
    resolved_cfg = resolve_config_path(path)
    if not resolved_cfg.is_file():
        raise FileNotFoundError(
            f"Config file not found: {resolved_cfg}. "
            "Run from the Antitype directory or pass --config / set ANTITYPE_CONFIG."
        )
    base_dir = resolved_cfg.resolve().parent
    resolved_dotenv = dotenv_path if dotenv_path is not None else (base_dir / ".env")
    load_dotenv_file(resolved_dotenv)
    raw = tomllib.loads(resolved_cfg.read_text(encoding="utf-8"))
    return AntitypeConfig(
        livekit=_build_section(LiveKitConfig, "livekit", raw.get("livekit", {})),
        anthropic=_build_section(AnthropicConfig, "anthropic", raw.get("anthropic", {})),
        voice=_build_section(VoiceConfig, "voice", raw.get("voice", {})),
        stt=_build_section(SttConfig, "stt", raw.get("stt", {})),
        avatar=_build_section(AvatarConfig, "avatar", raw.get("avatar", {})),
        ui=_build_section(UiConfig, "ui", raw.get("ui", {})),
        safety=_build_section(SafetyConfig, "safety", raw.get("safety", {})),
        base_dir=base_dir,
        config_path=resolved_cfg.resolve(),
    )
