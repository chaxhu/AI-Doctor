"""Tests for the speech layer: transcription dispatch and voice synthesis."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_doctor.config import Settings
from ai_doctor.exceptions import SpeechSynthesisError, TranscriptionError
from ai_doctor.speech import stt, tts


class StubGroqAudio:
    """Mimics ``groq.Groq().audio.transcriptions``."""

    def __init__(self, text="hello there", error=None):
        self.calls: list[dict] = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))
        self._text = text
        self._error = error

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return SimpleNamespace(text=self._text)


class TestTranscriber:
    def test_uses_the_configured_backend_by_default(self, settings):
        assert stt.Transcriber(settings).backend == settings.stt_backend

    def test_backend_can_be_overridden(self, settings):
        assert stt.Transcriber(settings, backend="local").backend == "local"

    def test_hosted_transcription_returns_the_text(self, settings, tmp_path, sample_recording):
        from ai_doctor.modalities.audio import write_wav

        path = write_wav(tmp_path / "note.wav", sample_recording[1], sample_recording[0])
        transcriber = stt.Transcriber(settings, backend="groq")
        transcriber._groq_client = StubGroqAudio("my back is itchy")
        assert transcriber.transcribe(path) == "my back is itchy"

    def test_hosted_transcription_passes_the_configured_model(
        self, settings, tmp_path, sample_recording
    ):
        from ai_doctor.modalities.audio import write_wav

        path = write_wav(tmp_path / "note.wav", sample_recording[1], sample_recording[0])
        transcriber = stt.Transcriber(settings, backend="groq")
        stub = StubGroqAudio()
        transcriber._groq_client = stub
        transcriber.transcribe(path, language="en")
        assert stub.calls[0]["model"] == settings.stt_model
        assert stub.calls[0]["language"] == "en"

    def test_silence_is_reported_as_a_transcription_error(
        self, settings, tmp_path, sample_recording
    ):
        from ai_doctor.modalities.audio import write_wav

        path = write_wav(tmp_path / "note.wav", sample_recording[1], sample_recording[0])
        transcriber = stt.Transcriber(settings, backend="groq")
        transcriber._groq_client = StubGroqAudio("   ")
        with pytest.raises(TranscriptionError, match="No speech was detected"):
            transcriber.transcribe(path)

    def test_backend_failures_are_wrapped(self, settings, tmp_path, sample_recording):
        from ai_doctor.modalities.audio import write_wav

        path = write_wav(tmp_path / "note.wav", sample_recording[1], sample_recording[0])
        transcriber = stt.Transcriber(settings, backend="groq")
        transcriber._groq_client = StubGroqAudio(error=RuntimeError("network down"))
        with pytest.raises(TranscriptionError, match="network down"):
            transcriber.transcribe(path)

    def test_local_backend_calls_the_whisper_model(self, settings, tmp_path, sample_recording):
        from ai_doctor.modalities.audio import write_wav

        path = write_wav(tmp_path / "note.wav", sample_recording[1], sample_recording[0])
        transcriber = stt.Transcriber(settings, backend="local")
        transcriber._local_model = SimpleNamespace(
            transcribe=lambda _path, language="en": {"text": " offline result "}
        )
        assert transcriber.transcribe(path) == "offline result"

    def test_accepts_a_gradio_recording_tuple(self, settings, sample_recording):
        transcriber = stt.Transcriber(settings, backend="groq")
        transcriber._groq_client = StubGroqAudio("from the microphone")
        assert transcriber.transcribe(sample_recording) == "from the microphone"


class TestSynthesize:
    def test_rejects_empty_text(self, settings, tmp_path):
        with pytest.raises(SpeechSynthesisError, match="empty"):
            tts.synthesize("   ", tmp_path / "out.mp3", settings=settings)

    def test_gtts_path_writes_a_file(self, settings, tmp_path, monkeypatch):
        written = {}

        class FakeGTTS:
            def __init__(self, text, lang, slow):
                written["text"] = text
                written["lang"] = lang

            def save(self, path):
                from pathlib import Path

                Path(path).write_bytes(b"ID3fake")

        monkeypatch.setattr(
            tts,
            "_synthesize_gtts",
            lambda text, path: FakeGTTS(text, "en", False).save(path),
        )
        output = tts.synthesize("hello", tmp_path / "out.mp3", provider="gtts", settings=settings)
        assert output.read_bytes() == b"ID3fake"
        assert written["text"] == "hello"

    def test_creates_missing_parent_directories(self, settings, tmp_path, monkeypatch):
        monkeypatch.setattr(
            tts, "_synthesize_gtts", lambda _text, path: path.write_bytes(b"ID3fake")
        )
        target = tmp_path / "nested" / "deeper" / "out.mp3"
        assert tts.synthesize("hello", target, provider="gtts", settings=settings).is_file()


class TestElevenLabsVoiceResolution:
    def test_a_voice_id_passes_straight_through(self):
        voice_id = "9BWtsMINqrJLrRacOk9x"
        assert tts._resolve_voice_id(object(), voice_id) == voice_id

    def test_a_name_is_looked_up_on_the_account(self):
        client = SimpleNamespace(
            voices=SimpleNamespace(
                get_all=lambda: SimpleNamespace(
                    voices=[SimpleNamespace(name="Custom", voice_id="abc123")]
                )
            )
        )
        assert tts._resolve_voice_id(client, "custom") == "abc123"

    def test_falls_back_to_the_built_in_map_when_lookup_fails(self):
        class Broken:
            @property
            def voices(self):
                raise RuntimeError("unauthorised")

        assert tts._resolve_voice_id(Broken(), "Aria") == tts._KNOWN_VOICE_IDS["aria"]

    def test_an_unknown_voice_raises_with_guidance(self):
        client = SimpleNamespace(voices=SimpleNamespace(get_all=lambda: SimpleNamespace(voices=[])))
        with pytest.raises(SpeechSynthesisError, match="Unknown ElevenLabs voice"):
            tts._resolve_voice_id(client, "NoSuchVoice")


class TestCollectBytes:
    def test_passes_bytes_through(self):
        assert tts._collect_bytes(b"abc") == b"abc"

    def test_joins_a_chunk_iterator(self):
        assert tts._collect_bytes(iter([b"ab", b"cd"])) == b"abcd"

    def test_empty_output_raises(self):
        with pytest.raises(SpeechSynthesisError, match="no audio"):
            tts._collect_bytes(iter([]))


class TestPlayback:
    def test_windows_uses_the_wpf_player_not_soundplayer(self, tmp_path, monkeypatch):
        # Media.SoundPlayer cannot decode MP3; the WPF MediaPlayer can.
        monkeypatch.setattr(tts.platform, "system", lambda: "Windows")
        path = tmp_path / "a.mp3"
        path.write_bytes(b"x")
        command = tts._playback_command(path)
        assert command is not None
        joined = " ".join(command)
        assert "MediaPlayer" in joined
        assert "SoundPlayer" not in joined

    def test_macos_uses_afplay(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts.platform, "system", lambda: "Darwin")
        path = tmp_path / "a.mp3"
        path.write_bytes(b"x")
        assert tts._playback_command(path)[0] == "afplay"

    def test_linux_picks_an_available_player(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts.platform, "system", lambda: "Linux")
        monkeypatch.setattr(tts.shutil, "which", lambda name: name == "mpg123")
        path = tmp_path / "a.mp3"
        path.write_bytes(b"x")
        assert tts._playback_command(path)[0] == "mpg123"

    def test_no_player_available_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts.platform, "system", lambda: "Linux")
        monkeypatch.setattr(tts.shutil, "which", lambda _name: None)
        path = tmp_path / "a.mp3"
        path.write_bytes(b"x")
        assert tts._playback_command(path) is None

    def test_playing_a_missing_file_is_a_no_op(self, tmp_path):
        # Playback is a convenience; a missing file must not crash the caller.
        tts.play_audio(tmp_path / "does-not-exist.mp3")

    def test_a_failing_player_is_swallowed(self, tmp_path, monkeypatch):
        path = tmp_path / "a.mp3"
        path.write_bytes(b"x")
        monkeypatch.setattr(tts, "_playback_command", lambda _p: ["definitely-not-a-real-binary"])
        tts.play_audio(path)


class TestProviderSelection:
    def test_defaults_to_the_configured_provider(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(
            tts, "_synthesize_gtts", lambda _t, path: (calls.append("gtts"), path.write_bytes(b"x"))
        )
        settings = Settings(tts_provider="gtts", _env_file=None)  # type: ignore[call-arg]
        tts.synthesize("hello", tmp_path / "o.mp3", settings=settings)
        assert calls == ["gtts"]

    def test_explicit_provider_wins(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(
            tts,
            "_synthesize_elevenlabs",
            lambda _t, path, _s: (calls.append("11l"), path.write_bytes(b"x")),
        )
        settings = Settings(tts_provider="gtts", _env_file=None)  # type: ignore[call-arg]
        tts.synthesize("hello", tmp_path / "o.mp3", provider="elevenlabs", settings=settings)
        assert calls == ["11l"]
