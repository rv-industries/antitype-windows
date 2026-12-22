"""Offline provider/config/CLI checks: never call hosted speech or fetch weights."""

import asyncio
from dataclasses import replace
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

import numpy as np
from livekit import rtc

from antitype import cli
from antitype.config import VoiceConfig, SttConfig, load_config
from antitype.stt import create_stt
from antitype.stt.faster_whisper_stt import FasterWhisperSTT, _audio_buffer_to_16k_f32
from antitype.voice import create_tts, warmup_tts, wrap_livekit_tts


class SpeechTests(unittest.TestCase):
    def config(self, root):
        path = Path(root) / "antitype.toml"
        path.write_text('[voice]\nvoice_id="consented-id"\nvoice_consent=true\n[avatar]\navatar_id="own-avatar"\n')
        return load_config(path, dotenv_path=Path(root) / ".none")

    def env(self):
        return mock.patch.dict(os.environ, {
            "LIVEKIT_URL": "wss://example.invalid", "LIVEKIT_API_KEY": "test",
            "LIVEKIT_API_SECRET": "test", "ANTHROPIC_API_KEY": "test",
            "ANAM_API_KEY": "test", "ELEVEN_API_KEY": "test",
        })

    def test_imports_do_not_load_mlx_or_quartz(self):
        result = subprocess.run([
            sys.executable, "-c",
            "import sys; import antitype.cli, antitype.voice, antitype.stt; "
            "assert not any(x.split('.')[0] in {'mlx','mlx_audio','mlx_whisper','Quartz','AppKit'} for x in sys.modules)",
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_portable_defaults_and_configurable_upstream_strings(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = self.config(root)
            self.assertEqual(cfg.voice.provider, "elevenlabs")
            self.assertEqual(cfg.stt.provider, "faster-whisper")
            path = cfg.config_path
            with path.open("a") as f:
                f.write('\n[anthropic]\nmodel="custom-model"\ncomputer_toolset="custom-toolset"\n')
            cfg = load_config(path)
            self.assertEqual(cfg.anthropic.model, "custom-model")
            self.assertEqual(cfg.anthropic.computer_toolset, "custom-toolset")

    def test_invalid_provider_and_config_values_fail(self):
        for kwargs in ({"provider": "typo"}, {"voice_consent": "false"}, {"model": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VoiceConfig(**kwargs)
        for kwargs in ({"provider": "typo"}, {"cpu_threads": 0}, {"cpu_threads": True}, {"language": None}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SttConfig(**kwargs)

    def test_elevenlabs_passes_only_existing_voice_parameters(self):
        with self.env(), mock.patch("livekit.plugins.elevenlabs.TTS") as factory:
            cfg = VoiceConfig(voice_id="own-voice", voice_consent=True, model="custom-model")
            create_tts(cfg)
            factory.assert_called_once_with(
                api_key="test", voice_id="own-voice", model="custom-model", encoding="pcm_24000",
            )

    def test_elevenlabs_refuses_missing_consent_id_or_key(self):
        for kwargs in ({"voice_id": ""}, {"voice_consent": False}):
            with self.subTest(kwargs=kwargs), self.env(), self.assertRaises(ValueError):
                create_tts(replace(VoiceConfig(voice_id="id", voice_consent=True), **kwargs))
        with mock.patch.dict(os.environ, {"ELEVEN_API_KEY": ""}), self.assertRaises(RuntimeError):
            create_tts(VoiceConfig(voice_id="id", voice_consent=True))

    def test_native_cloud_streaming_does_not_warm_or_wrap(self):
        engine = SimpleNamespace(capabilities=SimpleNamespace(streaming=True), prewarm=mock.Mock())
        asyncio.run(warmup_tts(engine))
        engine.prewarm.assert_not_called()  # no connection/text sent during prewarm
        self.assertIs(wrap_livekit_tts(engine), engine)

    def test_mlx_factories_remain_lazy_and_configurable(self):
        tts_factory = mock.Mock()
        stt_factory = mock.Mock()
        with mock.patch.dict(sys.modules, {
            "antitype.voice.qwen_tts": SimpleNamespace(QwenLiveKitTTS=tts_factory),
            "antitype.stt.whisper_stt": SimpleNamespace(MlxWhisperSTT=stt_factory),
        }):
            vc = VoiceConfig(provider="mlx", model="local-qwen")
            sc = SttConfig(provider="mlx", model="local-whisper", language="")
            create_tts(vc, base_dir=Path("/test"))
            create_stt(sc)
            tts_factory.from_config.assert_called_once_with(vc, base_dir=Path("/test"))
            stt_factory.from_config.assert_called_once_with(sc, language=None)

    def test_cloud_preflight_needs_no_reference_audio_or_cloud_model_cache(self):
        with tempfile.TemporaryDirectory() as root, self.env():
            cfg = self.config(root)
            with mock.patch.object(cli, "_speech_model_cached", return_value=True) as cache:
                errors, _ = cli.run_preflight(cfg, no_hands=True)
                self.assertEqual(errors, [])
                cache.assert_called_once_with(cfg, "Whisper STT", cfg.stt.model)
            self.assertFalse((Path(root) / "data/voice_ref.wav").exists())

    def test_preflight_reports_consent_id_and_key(self):
        with tempfile.TemporaryDirectory() as root, self.env():
            cfg = self.config(root)
            cfg = replace(cfg, voice=VoiceConfig())
            with mock.patch.dict(os.environ, {"ELEVEN_API_KEY": ""}), mock.patch.object(cli, "_speech_model_cached", return_value=True):
                errors, _ = cli.run_preflight(cfg, no_hands=True)
            self.assertTrue(any("ELEVEN_API_KEY" in e for e in errors))
            self.assertTrue(any("voice_id" in e for e in errors))
            self.assertTrue(any("consent" in e for e in errors))

    def test_mlx_preflight_rejects_windows_without_importing_mlx(self):
        with tempfile.TemporaryDirectory() as root, self.env():
            cfg = self.config(root)
            cfg = replace(cfg, voice=VoiceConfig(provider="mlx"), stt=SttConfig(provider="mlx"))
            with mock.patch.object(cli.sys, "platform", "win32"), mock.patch.object(cli, "_speech_model_cached", return_value=True):
                errors, _ = cli._voice_preflight(cfg)
            self.assertTrue(any("MLX TTS requires" in e for e in errors))
            self.assertTrue(any("MLX STT requires" in e for e in errors))

    def test_prefetch_uses_faster_whisper_alias_and_no_cloud_tts(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = self.config(root)
            with mock.patch.object(cli, "load_config", return_value=cfg), \
                 mock.patch("faster_whisper.utils.download_model", return_value=root) as download, \
                 mock.patch("livekit.plugins.silero.VAD.load") as vad, \
                 mock.patch("huggingface_hub.snapshot_download") as hf:
                self.assertEqual(cli._cmd_prefetch(), 0)
            download.assert_called_once_with("small.en", local_files_only=False)
            hf.assert_not_called()
            vad.assert_called_once()

    def test_cache_checks_ctranslate_files_and_never_downloads(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = self.config(root)
            with mock.patch("faster_whisper.utils.download_model", return_value=root) as download:
                self.assertFalse(cli._speech_model_cached(cfg, "Whisper STT", cfg.stt.model))
                for name in ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json"):
                    (Path(root) / name).touch()
                self.assertTrue(cli._speech_model_cached(cfg, "Whisper STT", cfg.stt.model))
                download.assert_called_with("small.en", local_files_only=True)

    def test_local_stt_paths_match_prefetch_and_runtime(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = self.config(root)
            (Path(root) / "weights").mkdir()
            cfg = replace(cfg, stt=SttConfig(model="weights"))
            with mock.patch("antitype.stt.create_stt") as factory:
                cli._create_configured_stt(cfg)
            # Windows TEMP can use an 8.3 alias while config paths are resolved
            # to the long user directory. Compare the actual target, not spelling.
            expected = Path(root) / "weights"
            self.assertTrue(Path(factory.call_args.args[0].model).samefile(expected))
            self.assertTrue(cli._speech_model_path(
                cfg, "Whisper STT", "weights", cached_only=True).samefile(expected))

    def test_cpu_int8_and_lazy_segments_are_consumed(self):
        engine = create_stt(SttConfig(model="custom-repo/model", cpu_threads=2))
        self.assertIsInstance(engine, FasterWhisperSTT)
        model = mock.Mock()
        model.transcribe.return_value = (
            iter([SimpleNamespace(text=" hello ", no_speech_prob=0.1, avg_logprob=-0.1)]),
            SimpleNamespace(language="en"),
        )
        with mock.patch("faster_whisper.WhisperModel", return_value=model) as factory:
            text, lang = engine._transcribe_sync(np.ones(16000, np.float32), "en")
            self.assertEqual((text, lang), ("hello", "en"))
            factory.assert_called_once_with("custom-repo/model", device="cpu", compute_type="int8", cpu_threads=2)
        asyncio.run(engine.aclose())

    def test_audio_downmix_resample_and_silence_skip(self):
        pcm = np.full((8000, 2), 4000, dtype=np.int16)
        frame = rtc.AudioFrame(data=pcm.tobytes(), sample_rate=8000, num_channels=2, samples_per_channel=8000)
        audio = _audio_buffer_to_16k_f32(frame)
        self.assertGreater(len(audio), 15000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertAlmostEqual(float(audio[1000]), 4000 / 32768, places=3)
        engine = FasterWhisperSTT(SttConfig())
        silence = rtc.AudioFrame(data=bytes(3200), sample_rate=16000, num_channels=1, samples_per_channel=1600)
        with mock.patch.object(engine, "_transcribe_sync") as recognize:
            event = asyncio.run(engine._recognize_impl(silence))
            recognize.assert_not_called()
            self.assertEqual(event.alternatives[0].text, "")
        asyncio.run(engine.aclose())

    def test_test_voice_writes_selected_engine_pcm(self):
        class Stream:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def __aiter__(self):
                async def chunks():
                    yield SimpleNamespace(frame=SimpleNamespace(data=b"\0\0" * 240))
                return chunks()
        engine = SimpleNamespace(
            num_channels=1, sample_rate=24000,
            synthesize=mock.Mock(return_value=Stream()), aclose=mock.AsyncMock(),
        )
        with tempfile.TemporaryDirectory() as root, self.env():
            cfg = self.config(root)
            with mock.patch.object(cli, "load_config", return_value=cfg), mock.patch("antitype.voice.create_tts", return_value=engine):
                self.assertEqual(cli._cmd_test_voice(), 0)
            with wave.open(str(Path(root) / "data/test_voice.wav")) as wav:
                self.assertEqual(wav.getnframes(), 240)
                self.assertEqual(wav.getframerate(), 24000)
            engine.aclose.assert_awaited_once()

    def test_onboard_portable_provider_needs_no_voice_reference(self):
        with tempfile.TemporaryDirectory() as root, self.env():
            cfg = self.config(root)
            with mock.patch.object(cli, "_speech_model_cached", return_value=True):
                self.assertEqual(cli._cmd_onboard(cfg.config_path), 0)

    def test_prewarm_loads_selected_stt_once_but_does_not_contact_cloud(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = self.config(root)
            opts = cli._SpawnOptions(task="", no_hands=True, max_steps=1, greeting="", avatar_id="")
            stt_engine = SimpleNamespace(warmup=mock.AsyncMock())
            with mock.patch.object(cli, "_create_configured_stt", return_value=stt_engine) as factory, \
                 mock.patch("antitype.voice.create_tts") as voice_factory:
                asyncio.run(cli._prewarm_speech(cfg, opts))
            factory.assert_called_once_with(cfg)
            stt_engine.warmup.assert_awaited_once()
            voice_factory.assert_not_called()
            self.assertIs(opts.prewarmed_stt, stt_engine)
            self.assertIsNone(opts.prewarmed_tts)

    def test_prewarm_mlx_uses_configured_local_voice(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = self.config(root)
            cfg = replace(cfg, voice=VoiceConfig(provider="mlx", model="custom-qwen"))
            opts = cli._SpawnOptions(task="", no_hands=True, max_steps=1, greeting="", avatar_id="")
            stt_engine = SimpleNamespace(warmup=mock.AsyncMock())
            voice_engine = SimpleNamespace(warmup=mock.AsyncMock())
            with mock.patch.object(cli, "_create_configured_stt", return_value=stt_engine), \
                 mock.patch("antitype.voice.create_tts", return_value=voice_engine) as factory:
                asyncio.run(cli._prewarm_speech(cfg, opts))
            factory.assert_called_once_with(cfg.voice, base_dir=cfg.base_dir)
            voice_engine.warmup.assert_awaited_once()
            self.assertIs(opts.prewarmed_tts, voice_engine)

    def test_failed_killswitch_halts_before_speech_or_worker_start(self):
        import antitype.hands

        desktop = mock.Mock()
        kill = mock.Mock()
        kill.start.return_value = False
        ctx = SimpleNamespace(room=SimpleNamespace(name="test-offline"), connect=mock.AsyncMock())
        with tempfile.TemporaryDirectory() as root, self.env():
            cfg = self.config(root)
            opts = cli._SpawnOptions(task="offline", no_hands=False, max_steps=1, greeting="", avatar_id="own-avatar")
            with mock.patch.object(antitype.hands, "DesktopController", return_value=desktop), \
                 mock.patch.object(antitype.hands, "KillSwitch", return_value=kill), \
                 mock.patch("livekit.api.LiveKitAPI") as api, \
                 mock.patch("antitype.voice.create_tts") as tts_factory:
                # Stub cleanup too: never connect even during failure handling.
                api.return_value.__aenter__ = mock.AsyncMock(side_effect=RuntimeError("offline"))
                with self.assertRaisesRegex(RuntimeError, "Kill-switch failed"):
                    asyncio.run(cli._make_spawn_entrypoint(cfg, opts)(ctx))
            desktop.halt.assert_called_once()
            tts_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
