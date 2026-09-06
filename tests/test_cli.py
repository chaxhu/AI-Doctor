"""Tests for the command-line interface."""

from __future__ import annotations

import json

import pytest

from ai_doctor import cli
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.exceptions import LLMError
from tests.conftest import FakeChatClient, FakeTranscriber


@pytest.fixture
def wired_cli(monkeypatch, settings, fake_client, fake_transcriber):
    """Point ``ai-doctor diagnose`` at an engine backed by test doubles."""
    engine = DiagnosticEngine(settings=settings, client=fake_client, transcriber=fake_transcriber)
    monkeypatch.setattr("ai_doctor.core.engine.DiagnosticEngine", lambda *a, **k: engine)
    return engine


class TestParser:
    def test_requires_a_subcommand(self):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args([])

    def test_parses_diagnose_flags(self):
        args = cli.build_parser().parse_args(["diagnose", "--text", "hello", "--json", "--speak"])
        assert args.command == "diagnose"
        assert args.text == "hello"
        assert args.as_json is True
        assert args.speak is True

    def test_short_flags(self):
        args = cli.build_parser().parse_args(["diagnose", "-t", "hi", "-i", "x.png"])
        assert args.text == "hi"
        assert args.image.name == "x.png"

    def test_version_exits_cleanly(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli.build_parser().parse_args(["--version"])
        assert excinfo.value.code == 0
        assert "ai-doctor" in capsys.readouterr().out


class TestDiagnoseCommand:
    def test_prints_markdown_by_default(self, wired_cli, capsys):
        assert cli.main(["diagnose", "--text", "my back itches"]) == cli.EXIT_OK
        out = capsys.readouterr().out
        assert "Allergic contact dermatitis" in out
        assert "Recommended actions" in out

    def test_json_flag_prints_a_parseable_report(self, wired_cli, capsys):
        assert cli.main(["diagnose", "--text", "my back itches", "--json"]) == cli.EXIT_OK
        payload = json.loads(capsys.readouterr().out)
        assert payload["diagnosis"] == "Allergic contact dermatitis"
        assert payload["modalities_used"] == ["text"]

    def test_image_input(self, wired_cli, tmp_path, sample_image, capsys):
        path = tmp_path / "rash.png"
        sample_image.save(path)
        assert cli.main(["diagnose", "--image", str(path)]) == cli.EXIT_OK
        assert "Allergic contact dermatitis" in capsys.readouterr().out

    def test_no_input_is_a_usage_error(self, wired_cli, capsys):
        assert cli.main(["diagnose"]) == cli.EXIT_USAGE
        assert "at least one of" in capsys.readouterr().err

    def test_missing_image_file_is_a_usage_error(self, wired_cli, capsys):
        assert cli.main(["diagnose", "--image", "no-such-file.png"]) == cli.EXIT_USAGE
        assert "file not found" in capsys.readouterr().err

    def test_record_and_audio_together_is_a_usage_error(self, wired_cli, tmp_path, capsys):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        result = cli.main(["diagnose", "--audio", str(audio), "--record"])
        assert result == cli.EXIT_USAGE
        assert "not both" in capsys.readouterr().err

    def test_speak_flag_synthesises_and_plays(self, wired_cli, monkeypatch):
        spoken = {}
        monkeypatch.setattr(
            "ai_doctor.speech.tts.synthesize",
            lambda text, path, **_kw: (spoken.update(text=text), path.write_bytes(b"x"), path)[-1],
        )
        monkeypatch.setattr(
            "ai_doctor.speech.tts.play_audio", lambda path: spoken.update(played=True)
        )
        assert cli.main(["diagnose", "--text", "hello", "--speak"]) == cli.EXIT_OK
        assert "Allergic contact dermatitis" in spoken["text"]
        assert spoken["played"] is True

    def test_engine_errors_become_exit_code_one(self, monkeypatch, settings, capsys):
        engine = DiagnosticEngine(
            settings=settings,
            client=FakeChatClient(error=LLMError("upstream is down")),
            transcriber=FakeTranscriber(),
        )
        monkeypatch.setattr("ai_doctor.core.engine.DiagnosticEngine", lambda *a, **k: engine)
        assert cli.main(["diagnose", "--text", "hello"]) == cli.EXIT_ERROR
        assert "upstream is down" in capsys.readouterr().err


class TestTranscribeCommand:
    def test_prints_the_transcript(self, monkeypatch, tmp_path, sample_recording, capsys):
        from ai_doctor.modalities.audio import write_wav

        path = write_wav(tmp_path / "note.wav", sample_recording[1], sample_recording[0])
        monkeypatch.setattr(
            "ai_doctor.speech.stt.Transcriber",
            lambda **_kw: FakeTranscriber("spoken words here"),
        )
        assert cli.main(["transcribe", str(path)]) == cli.EXIT_OK
        assert "spoken words here" in capsys.readouterr().out

    def test_missing_file_is_a_usage_error(self, capsys):
        assert cli.main(["transcribe", "no-such-file.wav"]) == cli.EXIT_USAGE
        assert "File not found" in capsys.readouterr().err


class TestSayCommand:
    def test_writes_a_file_without_playing_it(self, monkeypatch, tmp_path, capsys):
        played = []
        monkeypatch.setattr(
            "ai_doctor.speech.tts.synthesize",
            lambda _text, path, **_kw: (path.write_bytes(b"x"), path)[-1],
        )
        monkeypatch.setattr("ai_doctor.speech.tts.play_audio", lambda path: played.append(path))
        target = tmp_path / "advice.mp3"
        assert cli.main(["say", "rest up", "-o", str(target), "--no-play"]) == cli.EXIT_OK
        assert target.is_file()
        assert played == []
        assert str(target) in capsys.readouterr().out


class TestUtf8Output:
    def test_stdout_is_reconfigured_for_utf8(self, monkeypatch):
        # The Markdown report contains emoji, which crash a cp1252 console.
        calls = []

        class Stream:
            def reconfigure(self, **kwargs):
                calls.append(kwargs)

        monkeypatch.setattr(cli.sys, "stdout", Stream())
        monkeypatch.setattr(cli.sys, "stderr", Stream())
        cli._force_utf8_stdout()
        assert all(call["encoding"] == "utf-8" for call in calls)
        assert len(calls) == 2

    def test_streams_without_reconfigure_are_tolerated(self, monkeypatch):
        monkeypatch.setattr(cli.sys, "stdout", object())
        monkeypatch.setattr(cli.sys, "stderr", object())
        cli._force_utf8_stdout()
