#!/usr/bin/env python
"""Verify an AI Doctor installation before you rely on it.

Checks, in order: the package imports, optional extras, configuration, and
finally a real round trip to Groq (unless ``--offline`` is passed).

    python scripts/check_setup.py
    python scripts/check_setup.py --offline    # skip the live API call

Exit code 0 means everything required is working.
"""

from __future__ import annotations

import argparse
import importlib
import sys

OK = "[ OK ]"
WARN = "[WARN]"
FAIL = "[FAIL]"

# (import name, pip extra, what it unlocks, required?)
OPTIONAL_DEPENDENCIES = [
    ("groq", "core", "Diagnosis and hosted transcription", True),
    ("PIL", "core", "Image analysis", True),
    ("numpy", "core", "Microphone audio handling", True),
    ("gradio", "ui", "The web interface (ai-doctor ui)", False),
    ("fastapi", "api", "The REST API (ai-doctor serve)", False),
    ("gtts", "speech", "Free text-to-speech", False),
    ("elevenlabs", "speech", "Premium text-to-speech", False),
    ("speech_recognition", "mic", "Microphone capture (--record)", False),
    ("whisper", "local-stt", "Offline transcription (STT_BACKEND=local)", False),
]


def _report(status: str, message: str) -> None:
    print(f"{status} {message}")


def check_package() -> bool:
    """The package itself must import."""
    try:
        import ai_doctor
    except ImportError as exc:
        _report(FAIL, f"Cannot import ai_doctor: {exc}")
        print('       Fix: pip install -e ".[app]"')
        return False
    _report(OK, f"ai_doctor {ai_doctor.__version__} imports cleanly")
    return True


def check_dependencies() -> bool:
    """Report which extras are installed. Only the required ones can fail."""
    all_required_present = True
    for module, extra, purpose, required in OPTIONAL_DEPENDENCIES:
        try:
            importlib.import_module(module)
        except ImportError:
            if required:
                _report(FAIL, f"{module:<20} missing - {purpose}")
                print(f"       Fix: pip install 'ai-doctor[{extra}]'")
                all_required_present = False
            else:
                _report(WARN, f"{module:<20} not installed - {purpose} unavailable")
        else:
            _report(OK, f"{module:<20} {purpose}")
    return all_required_present


def check_configuration() -> bool:
    """The Groq key is the one hard requirement."""
    from ai_doctor.config import get_settings

    settings = get_settings()

    if settings.groq_api_key:
        _report(OK, f"GROQ_API_KEY is set ({settings.groq_api_key[:6]}...)")
    else:
        _report(FAIL, "GROQ_API_KEY is not set")
        print("       Fix: cp .env.example .env, then add your key from")
        print("            https://console.groq.com/keys")
        return False

    if settings.tts_provider == "elevenlabs" and not settings.elevenlabs_api_key:
        _report(FAIL, "TTS_PROVIDER=elevenlabs but ELEVENLABS_API_KEY is not set")
        return False

    _report(OK, f"Diagnosis model: {settings.diagnosis_model}")
    _report(OK, f"STT backend: {settings.stt_backend} · TTS: {settings.tts_provider}")
    return True


def check_live_call() -> bool:
    """Run one real diagnosis to prove the credentials and model actually work."""
    from ai_doctor.core.engine import DiagnosticEngine
    from ai_doctor.exceptions import AIDoctorError

    print("\nRunning a live diagnosis (this calls the Groq API)...")
    try:
        report = DiagnosticEngine().diagnose(
            text="I have had a mild sore throat and a runny nose for two days."
        )
    except AIDoctorError as exc:
        _report(FAIL, f"The live call failed: {exc}")
        return False

    _report(OK, f"Diagnosis: {report.diagnosis}")
    _report(OK, f"Urgency: {report.urgency.value} · {len(report.differential)} differentials")
    if report.latency_seconds is not None:
        _report(OK, f"Latency: {report.latency_seconds:.2f}s")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--offline", action="store_true", help="Skip the live API call.")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    print("AI Doctor - setup check\n" + "=" * 40)

    print("\nPackage")
    if not check_package():
        return 1

    print("\nDependencies")
    dependencies_ok = check_dependencies()

    print("\nConfiguration")
    configuration_ok = check_configuration()

    live_ok = True
    if not args.offline and configuration_ok:
        live_ok = check_live_call()

    print("\n" + "=" * 40)
    if dependencies_ok and configuration_ok and live_ok:
        print("Everything checks out. Start with:  ai-doctor ui")
        return 0
    print("Some checks failed - see the fixes suggested above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
