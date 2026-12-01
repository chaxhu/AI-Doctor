"""Command-line interface.

ai-doctor diagnose --text "I have a sore throat and fever"
ai-doctor diagnose --image rash.jpg --text "itchy for three days"
ai-doctor diagnose --audio note.mp3 --speak
ai-doctor diagnose --record --json
ai-doctor transcribe note.mp3
ai-doctor say "Please rest and drink fluids" --output advice.mp3
ai-doctor index build --corpus data/rag/raw/mplus_topics_2026-12-01.xml
ai-doctor index info
ai-doctor ui
ai-doctor serve
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

from ai_doctor import __version__
from ai_doctor.exceptions import AIDoctorError
from ai_doctor.logging_utils import configure_logging, get_logger
from ai_doctor.rag.base import Embedder

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


def _force_utf8_stdout() -> None:
    """Make emoji-bearing Markdown printable on legacy Windows code pages.

    Without this, ``print(report.to_markdown())`` raises ``UnicodeEncodeError``
    on a cp1252 console.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # An unusual stream (one replaced in tests, a closed handle) may refuse.
            with contextlib.suppress(ValueError, OSError):
                reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for every sub-command."""
    parser = argparse.ArgumentParser(
        prog="ai-doctor",
        description="Multi-modal AI medical diagnostic assistant (text, image and voice).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--version", action="version", version=f"ai-doctor {__version__}")
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override the configured log level.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- diagnose ---
    diagnose = subparsers.add_parser(
        "diagnose", help="Produce an assessment from text, an image and/or audio."
    )
    diagnose.add_argument("--text", "-t", help="The patient's description of their symptoms.")
    diagnose.add_argument("--image", "-i", type=Path, help="Path to a medical image.")
    diagnose.add_argument("--audio", "-a", type=Path, help="Path to a voice note.")
    diagnose.add_argument(
        "--record",
        action="store_true",
        help="Record a voice note from the microphone instead of passing --audio.",
    )
    diagnose.add_argument(
        "--record-seconds",
        type=float,
        default=30.0,
        help="Maximum recording length when using --record (default: 30).",
    )
    diagnose.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the structured report as JSON instead of Markdown.",
    )
    diagnose.add_argument(
        "--speak", action="store_true", help="Read the assessment aloud when it is ready."
    )
    diagnose.add_argument("--model", help="Override the inference model for this call.")

    # --- transcribe ---
    transcribe = subparsers.add_parser("transcribe", help="Transcribe an audio file to text.")
    transcribe.add_argument("audio", type=Path, help="Path to the audio file.")
    transcribe.add_argument(
        "--backend", choices=["groq", "local"], default=None, help="Override the STT backend."
    )

    # --- say ---
    say = subparsers.add_parser("say", help="Render text to speech.")
    say.add_argument("text", help="The text to speak.")
    say.add_argument("--output", "-o", type=Path, default=Path("speech.mp3"))
    say.add_argument("--provider", choices=["gtts", "elevenlabs"], default=None)
    say.add_argument("--no-play", action="store_true", help="Write the file without playing it.")

    # --- index ---
    index = subparsers.add_parser("index", help="Build or inspect the RAG reference index.")
    index_commands = index.add_subparsers(dest="index_command", required=True)
    build = index_commands.add_parser(
        "build", help="Chunk and embed a MedlinePlus XML file into a FAISS index."
    )
    build.add_argument(
        "--corpus", type=Path, required=True, help="Path to mplus_topics_<date>.xml."
    )
    build.add_argument("--out", type=Path, default=None, help="Index directory (RAG_INDEX_DIR).")
    build.add_argument("--chunk-tokens", type=int, default=None, help="Max tokens per chunk.")
    build.add_argument("--overlap", type=int, default=None, help="Overlap tokens between chunks.")
    info = index_commands.add_parser("info", help="Show how the current index was built.")
    info.add_argument("--dir", type=Path, default=None, help="Index directory (RAG_INDEX_DIR).")

    subparsers.add_parser("ui", help="Launch the Gradio web interface.")
    subparsers.add_parser("serve", help="Launch the FastAPI service.")

    return parser


def _cmd_diagnose(args: argparse.Namespace) -> int:
    from ai_doctor.core.engine import DiagnosticEngine

    audio: Path | None = args.audio
    if args.record:
        if audio is not None:
            print("Use either --audio or --record, not both.", file=sys.stderr)
            return EXIT_USAGE
        from ai_doctor.speech.recorder import record_audio

        audio = record_audio(
            Path(mkdtemp(prefix="ai_doctor_cli_")) / "recording.wav",
            phrase_time_limit=args.record_seconds,
        )

    if not any([args.text, args.image, audio]):
        print(
            "Nothing to diagnose. Pass at least one of --text, --image, --audio or --record.",
            file=sys.stderr,
        )
        return EXIT_USAGE

    for label, path in (("--image", args.image), ("--audio", args.audio)):
        if path is not None and not path.is_file():
            print(f"{label}: file not found: {path}", file=sys.stderr)
            return EXIT_USAGE

    engine = DiagnosticEngine()
    report = engine.diagnose(
        text=args.text,
        image=args.image,
        audio=audio,
        model=args.model,
    )

    if args.as_json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(report.to_markdown())

    if args.speak:
        from ai_doctor.speech.tts import play_audio, synthesize

        target = Path(mkdtemp(prefix="ai_doctor_cli_")) / "assessment.mp3"
        play_audio(synthesize(report.to_speech_text(), target))

    return EXIT_OK


def _cmd_transcribe(args: argparse.Namespace) -> int:
    from ai_doctor.speech.stt import Transcriber

    if not args.audio.is_file():
        print(f"File not found: {args.audio}", file=sys.stderr)
        return EXIT_USAGE

    print(Transcriber(backend=args.backend).transcribe(args.audio))
    return EXIT_OK


def _cmd_say(args: argparse.Namespace) -> int:
    from ai_doctor.speech.tts import play_audio, synthesize

    path = synthesize(args.text, args.output, provider=args.provider)
    print(f"Wrote {path}")
    if not args.no_play:
        play_audio(path)
    return EXIT_OK


def make_embedder(model_name: str) -> Embedder:
    """The embedder used by ``index build``. Tests replace this with a fake."""
    from ai_doctor.rag.embedder import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(model_name)


def _cmd_index_build(args: argparse.Namespace) -> int:
    from ai_doctor.config import get_settings
    from ai_doctor.rag.corpus import load_medlineplus_xml
    from ai_doctor.rag.index import build_index, save_index

    if not args.corpus.is_file():
        print(f"--corpus: file not found: {args.corpus}", file=sys.stderr)
        return EXIT_USAGE

    settings = get_settings()
    out_dir: Path = args.out or settings.rag_index_dir
    documents = load_medlineplus_xml(args.corpus)
    print(f"Loaded {len(documents)} English health topics from {args.corpus.name}.")

    index = build_index(
        documents,
        make_embedder(settings.rag_embedding_model),
        chunk_tokens=args.chunk_tokens or settings.rag_chunk_tokens,
        chunk_overlap=args.overlap if args.overlap is not None else settings.rag_chunk_overlap,
        corpus_name=args.corpus.name,
    )
    save_index(index, out_dir)
    print(f"Wrote {index.manifest['chunk_count']} chunks to {out_dir}.")
    return EXIT_OK


def _cmd_index_info(args: argparse.Namespace) -> int:
    from ai_doctor.config import get_settings
    from ai_doctor.rag.index import read_manifest

    manifest = read_manifest(args.dir or get_settings().rag_index_dir)
    print(json.dumps(manifest, indent=2))
    return EXIT_OK


def _cmd_index(args: argparse.Namespace) -> int:
    if args.index_command == "build":
        return _cmd_index_build(args)
    return _cmd_index_info(args)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns the process exit code."""
    _force_utf8_stdout()
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)

    handlers = {
        "diagnose": _cmd_diagnose,
        "transcribe": _cmd_transcribe,
        "say": _cmd_say,
        "index": _cmd_index,
    }

    try:
        if args.command == "ui":
            from ai_doctor.ui.app import run as run_ui

            run_ui()
            return EXIT_OK
        if args.command == "serve":
            from ai_doctor.api.main import run as run_api

            run_api()
            return EXIT_OK
        return handlers[args.command](args)
    except AIDoctorError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
