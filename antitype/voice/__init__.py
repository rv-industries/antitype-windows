"""Speech provider selection. MLX is imported only when explicitly selected."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from antitype.config import VoiceConfig, resolve_env


def create_tts(cfg: VoiceConfig, *, base_dir: Path | None = None) -> Any:
    if cfg.provider == "elevenlabs":
        from livekit.plugins import elevenlabs

        if not cfg.voice_id.strip():
            raise ValueError("Set [voice].voice_id to an existing, consented ElevenLabs voice ID.")
        if cfg.voice_consent is not True:
            raise ValueError("Set [voice].voice_consent = true only with the voice owner's consent.")
        return elevenlabs.TTS(
            api_key=resolve_env(cfg.api_key_env),
            voice_id=cfg.voice_id,
            model=cfg.model,
            encoding="pcm_24000",
        )
    if cfg.provider == "mlx":
        from .qwen_tts import QwenLiveKitTTS

        local_model = (base_dir or Path.cwd()) / Path(cfg.model).expanduser()
        if local_model.is_dir():
            cfg = replace(cfg, model=str(local_model))
        return QwenLiveKitTTS.from_config(cfg, base_dir=base_dir)
    raise ValueError(f"Unknown voice provider: {cfg.provider!r}")


async def warmup_tts(engine: Any) -> None:
    """Only local engines need inference warmup; never send cloud warmup text."""
    warmup = getattr(engine, "warmup", None)
    if warmup is not None:
        await warmup()


def wrap_livekit_tts(engine: Any, *, min_sentence_len: int = 120) -> Any:
    if engine.capabilities.streaming:
        return engine
    from livekit.agents import tokenize, tts

    return tts.StreamAdapter(
        tts=engine,
        sentence_tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=min_sentence_len),
    )


def __getattr__(name: str) -> Any:
    # Preserve the old public names without importing Apple-only packages on Windows.
    if name in {"QwenLiveKitTTS", "QwenVoiceSynthesizer"}:
        from . import qwen_tts

        return getattr(qwen_tts, name)
    raise AttributeError(name)


__all__ = ["create_tts", "warmup_tts", "wrap_livekit_tts"]
