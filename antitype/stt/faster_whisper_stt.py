"""Offline faster-whisper LiveKit adapter: CPU/int8, no Apple dependencies."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import uuid

from livekit import rtc
from livekit.agents import (
    APIConnectOptions,
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
    stt,
)
from livekit.agents.utils import AudioBuffer
import numpy as np

from antitype.config import SttConfig

TARGET_SAMPLE_RATE = 16000
_MIN_AUDIO_RMS = 0.003


def _audio_buffer_to_16k_f32(buffer: AudioBuffer) -> np.ndarray:
    frame = rtc.combine_audio_frames(buffer)
    if frame.samples_per_channel == 0:
        return np.zeros(0, dtype=np.float32)
    if frame.sample_rate != TARGET_SAMPLE_RATE:
        resampler = rtc.AudioResampler(
            input_rate=frame.sample_rate,
            output_rate=TARGET_SAMPLE_RATE,
            num_channels=frame.num_channels,
        )
        frames = resampler.push(frame) + resampler.flush()
        if not frames:
            return np.zeros(0, dtype=np.float32)
        frame = rtc.combine_audio_frames(frames)
    pcm = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
    if frame.num_channels > 1:
        pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32)


class FasterWhisperSTT(stt.STT):
    def __init__(self, cfg: SttConfig) -> None:
        super().__init__(capabilities=stt.STTCapabilities(
            streaming=False, interim_results=False, offline_recognize=True,
        ))
        self.cfg = cfg
        self._model = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-cpu")

    @classmethod
    def from_config(cls, cfg: SttConfig) -> FasterWhisperSTT:
        return cls(cfg)

    def _ensure_loaded(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.cfg.model, device="cpu", compute_type="int8",
                cpu_threads=self.cfg.cpu_threads,
            )
        return self._model

    def _transcribe_sync(self, audio: np.ndarray, language: str | None) -> tuple[str, str]:
        segments, info = self._ensure_loaded().transcribe(
            audio, language=language, beam_size=1, temperature=0.0,
            condition_on_previous_text=False, vad_filter=False,
        )
        # faster-whisper returns a lazy iterator: consume it on the worker thread.
        text = " ".join(
            s.text.strip() for s in segments
            if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)
        ).strip()
        return text, str(info.language or language or "en")

    async def warmup(self) -> None:
        await asyncio.get_running_loop().run_in_executor(
            self._executor, self._transcribe_sync,
            np.zeros(TARGET_SAMPLE_RATE // 2, dtype=np.float32),
            self.cfg.language or None,
        )

    async def _recognize_impl(
        self, buffer: AudioBuffer, *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        audio = _audio_buffer_to_16k_f32(buffer)
        lang = self.cfg.language if language is NOT_GIVEN else language
        text = ""
        if audio.size >= TARGET_SAMPLE_RATE // 10 and float(np.sqrt(np.mean(audio ** 2))) >= _MIN_AUDIO_RMS:
            text, lang = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._transcribe_sync, audio, lang or None,
            )
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=uuid.uuid4().hex[:12],
            alternatives=[stt.SpeechData(language=lang or "en", text=text)],
        )

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
