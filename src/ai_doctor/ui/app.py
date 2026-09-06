"""Gradio front end.

Three tabs - Text, Voice and Image - mirroring the interface described in the
project report, plus a Combined tab that exercises all three modalities at once.
Every tab funnels into the same :class:`~ai_doctor.core.engine.DiagnosticEngine`.

Launch with ``ai-doctor ui`` or ``python -m ai_doctor.ui.app``.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from ai_doctor.config import Settings, get_settings
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.exceptions import AIDoctorError
from ai_doctor.logging_utils import configure_logging, get_logger
from ai_doctor.modalities.audio import AudioInput
from ai_doctor.modalities.vision import ImageInput
from ai_doctor.speech.tts import synthesize

logger = get_logger(__name__)

CSS = """
.ai-doctor-title { text-align: center; margin-bottom: 0.25rem; }
.ai-doctor-title h1 { font-size: 2rem; margin-bottom: 0.25rem; }
.ai-doctor-subtitle { text-align: center; opacity: 0.75; margin-bottom: 1.25rem; }
.report-panel { min-height: 220px; }
footer { display: none !important; }
"""

INTRO = """
<div class="ai-doctor-title"><h1>&#129658; AI Doctor</h1></div>
<div class="ai-doctor-subtitle">
  A multi-modal diagnostic assistant &mdash; describe your symptoms, speak them, or show them.
</div>
"""

WELCOME = (
    "Your assessment will appear here.\n\n"
    "Describe what you are experiencing, record a voice note, or upload a photo of the "
    "affected area &mdash; then press **Analyse**."
)

EXAMPLE_QUERIES = [
    "I have been experiencing itchiness in my back for the last 3 days, and now there is a "
    "lot of redness in my skin. What could be causing it and what should I do?",
    "I have blurry vision, I cannot see distant objects, my eyes are drying up and I have a "
    "headache. What are the possible causes and what should I do?",
    "I have a high fever along with a sore throat and redness in my eyes. What am I likely "
    "suffering from?",
]


class UIController:
    """Adapts the engine to Gradio's callback style.

    Holds the engine and the currently displayed report so the "Read aloud"
    button can voice the assessment without re-running inference.
    """

    def __init__(self, engine: DiagnosticEngine | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.engine = engine or DiagnosticEngine(self.settings)
        self._audio_dir = Path(mkdtemp(prefix="ai_doctor_ui_"))
        self._counter = 0

    def diagnose(
        self,
        text: str | None = None,
        image: ImageInput | None = None,
        audio: AudioInput | None = None,
    ) -> tuple[str, dict[str, Any] | None, str]:
        """Run one diagnosis.

        Returns:
            ``(markdown, raw_json, speech_text)`` - the last value feeds the
            "Read aloud" button and is empty when the request failed.
        """
        try:
            report = self.engine.diagnose(
                text=text or None,
                image=image,
                audio=audio,
            )
        except AIDoctorError as exc:
            logger.warning("Diagnosis failed: %s", exc)
            return f"### \N{WARNING SIGN} Could not complete the assessment\n\n{exc}", None, ""
        except Exception as exc:  # noqa: BLE001 - never crash the UI thread
            logger.exception("Unexpected failure during diagnosis.")
            return f"### \N{WARNING SIGN} Unexpected error\n\n`{exc}`", None, ""

        return report.to_markdown(), report.model_dump(mode="json"), report.to_speech_text()

    def read_aloud(self, speech_text: str) -> str | None:
        """Synthesise the last assessment and return the audio path for playback."""
        if not speech_text or not speech_text.strip():
            return None
        self._counter += 1
        target = self._audio_dir / f"assessment_{self._counter}.mp3"
        try:
            return str(synthesize(speech_text, target, settings=self.settings))
        except AIDoctorError as exc:
            logger.warning("Speech synthesis failed: %s", exc)
            return None


def _gradio_major(gr: Any) -> int:
    """Best-effort major version of the installed gradio."""
    try:
        return int(str(gr.__version__).split(".", 1)[0])
    except (AttributeError, ValueError):  # pragma: no cover - unreleased builds
        return 0


def _appearance_kwargs(gr: Any) -> dict[str, Any]:
    """Theme and CSS arguments for ``gr.Blocks``.

    Gradio 6 moved ``theme`` and ``css`` from the ``Blocks`` constructor to
    ``launch()``, so passing them here warns. They are supplied to whichever
    call the installed version expects; see :func:`_launch_kwargs`.
    """
    if _gradio_major(gr) >= 6:
        return {}
    return {"theme": gr.themes.Soft(primary_hue="blue", secondary_hue="slate"), "css": CSS}


def _launch_kwargs(gr: Any) -> dict[str, Any]:
    """Version-dependent arguments for ``demo.launch()``.

    Gradio 6 accepts ``theme`` and ``css`` here and has dropped ``show_api``;
    Gradio 4 and 5 are the other way round.
    """
    if _gradio_major(gr) >= 6:
        return {"theme": gr.themes.Soft(primary_hue="blue", secondary_hue="slate"), "css": CSS}
    return {"show_api": False}


def build_ui(controller: UIController | None = None) -> Any:
    """Construct the Gradio ``Blocks`` app without launching it."""
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover - depends on environment
        from ai_doctor.exceptions import MissingDependencyError

        raise MissingDependencyError("gradio", "ui", "The web interface") from exc

    controller = controller or UIController()

    with gr.Blocks(
        title="AI Doctor - Multi-Modal Diagnostics",
        **_appearance_kwargs(gr),
    ) as demo:
        gr.HTML(INTRO)

        # State carrying the speech script for the most recent assessment.
        speech_state = gr.State("")

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("\N{MEMO} Text"):
                        text_box = gr.Textbox(
                            label="Describe your symptoms",
                            placeholder=(
                                "For example: I have had a sore throat and fever for two days..."
                            ),
                            lines=6,
                        )
                        gr.Examples(EXAMPLE_QUERIES, inputs=text_box, label="Example queries")
                        text_button = gr.Button("Analyse", variant="primary")

                    with gr.Tab("\N{STUDIO MICROPHONE} Voice"):
                        voice_input = gr.Audio(
                            label="Record or upload a voice note",
                            sources=["microphone", "upload"],
                            type="filepath",
                        )
                        gr.Markdown(
                            "_Speech is transcribed with Whisper before it reaches the model._"
                        )
                        voice_button = gr.Button("Transcribe & analyse", variant="primary")

                    with gr.Tab("\N{CAMERA} Image"):
                        image_input = gr.Image(
                            label="Upload a medical image (skin, X-ray, scan)",
                            sources=["upload", "webcam"],
                            type="pil",
                        )
                        image_note = gr.Textbox(
                            label="Add context (optional)",
                            placeholder=(
                                "Where on the body is this, and how long has it been there?"
                            ),
                            lines=2,
                        )
                        image_button = gr.Button("Analyse image", variant="primary")

                    with gr.Tab("\N{DIRECT HIT} Combined"):
                        gr.Markdown(
                            "Use every channel at once - the model fuses them into a single "
                            "assessment."
                        )
                        combo_text = gr.Textbox(label="Symptoms", lines=3)
                        with gr.Row():
                            combo_image = gr.Image(
                                label="Image", sources=["upload", "webcam"], type="pil"
                            )
                            combo_audio = gr.Audio(
                                label="Voice note",
                                sources=["microphone", "upload"],
                                type="filepath",
                            )
                        combo_button = gr.Button("Analyse everything", variant="primary")

            with gr.Column(scale=6):
                report_md = gr.Markdown(
                    value=WELCOME, label="Assessment", elem_classes=["report-panel"]
                )
                with gr.Row():
                    speak_button = gr.Button("\N{SPEAKER WITH THREE SOUND WAVES} Read aloud")
                    clear_button = gr.ClearButton(value="Clear")
                speech_player = gr.Audio(label="Spoken assessment", autoplay=True, visible=True)
                with gr.Accordion("Structured output (JSON)", open=False):
                    report_json = gr.JSON(label="DiagnosisReport")

        outputs = [report_md, report_json, speech_state]

        text_button.click(
            fn=lambda value: controller.diagnose(text=value),
            inputs=text_box,
            outputs=outputs,
            api_name="diagnose_text",
        )
        voice_button.click(
            fn=lambda value: controller.diagnose(audio=value),
            inputs=voice_input,
            outputs=outputs,
            api_name="diagnose_voice",
        )
        image_button.click(
            fn=lambda img, note: controller.diagnose(text=note, image=img),
            inputs=[image_input, image_note],
            outputs=outputs,
            api_name="diagnose_image",
        )
        combo_button.click(
            fn=lambda value, img, aud: controller.diagnose(text=value, image=img, audio=aud),
            inputs=[combo_text, combo_image, combo_audio],
            outputs=outputs,
            api_name="diagnose_multimodal",
        )
        speak_button.click(fn=controller.read_aloud, inputs=speech_state, outputs=speech_player)
        clear_button.add(
            [
                text_box,
                voice_input,
                image_input,
                image_note,
                combo_text,
                combo_image,
                combo_audio,
                report_json,
                speech_player,
            ]
        )

    return demo


def run() -> None:
    """Entry point for ``ai-doctor ui``."""
    import gradio as gr

    configure_logging()
    settings = get_settings()
    build_ui().launch(
        server_name=settings.ui_host,
        server_port=settings.ui_port,
        share=settings.ui_share,
        **_launch_kwargs(gr),
    )


if __name__ == "__main__":  # pragma: no cover
    run()
