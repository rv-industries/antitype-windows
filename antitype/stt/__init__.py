"""Configurable local speech recognition with lazy platform dependencies."""

from typing import Any

from antitype.config import SttConfig


def create_stt(cfg: SttConfig) -> Any:
    if cfg.provider == "faster-whisper":
        from .faster_whisper_stt import FasterWhisperSTT

        return FasterWhisperSTT.from_config(cfg)
    if cfg.provider == "mlx":
        from .whisper_stt import MlxWhisperSTT

        return MlxWhisperSTT.from_config(cfg, language=cfg.language or None)
    raise ValueError(f"Unknown STT provider: {cfg.provider!r}")


def __getattr__(name: str) -> Any:
    if name == "MlxWhisperSTT":
        from .whisper_stt import MlxWhisperSTT

        return MlxWhisperSTT
    raise AttributeError(name)


__all__ = ["create_stt"]
