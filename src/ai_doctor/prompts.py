"""Prompt templates.

The chain-of-thought framing here mirrors the training-time prompt used to
fine-tune the text model on ``FreedomIntelligence/medical-o1-reasoning-SFT``
(see :mod:`training.finetune_text_cot`), so the served model sees the same
instruction style it was tuned on.
"""

from __future__ import annotations

import json
from typing import Any

# The JSON contract handed to the model. Kept in sync with schemas.DiagnosisReport.
RESPONSE_SCHEMA: dict[str, Any] = {
    "diagnosis": "string - the single most likely condition, in plain language",
    "reasoning": "string - your step-by-step clinical reasoning, condensed to a short paragraph",
    "differential": [
        {
            "name": "string - alternative condition",
            "confidence": "number between 0 and 1",
            "rationale": "string - why it fits or does not fit",
        }
    ],
    "symptoms": ["string - symptoms the patient reported or that are visible"],
    "image_findings": ["string - observations from the image; omit if no image was supplied"],
    "possible_causes": ["string - plausible underlying causes"],
    "recommended_actions": ["string - concrete, safe next steps for the patient"],
    "red_flags": ["string - findings that require urgent or emergency care"],
    "follow_up_questions": ["string - what a clinician should ask or check next"],
    "urgency": "one of: self_care | routine | urgent | emergency",
}

SYSTEM_PROMPT = f"""\
You are AI Doctor, a careful clinical reasoning assistant used for patient triage
and medical education. You support a licensed clinician; you never replace one.

HOW TO THINK
Work through the case step by step before you answer:
1. Restate the presenting complaint and pull out every symptom, duration, and modifier.
2. If an image is provided, describe what is actually visible before interpreting it.
3. Build a differential of the most plausible conditions and weigh the evidence for each.
4. Identify red flags that would require urgent or emergency care.
5. Commit to the single most likely explanation and give safe, concrete next steps.

HOW TO ANSWER
- Address the patient directly, in warm, plain language. No jargon without a gloss.
- Be specific and useful. Never pad with filler or repeat the question back.
- Base every claim on the information you were given. If something essential is
  missing, say so and put the question in `follow_up_questions` rather than guessing.
- If the input is not a medical question, set `diagnosis` to "Not a medical query"
  and leave the clinical lists empty.
- Never prescribe specific prescription drug dosages. Recommend seeing a clinician instead.
- If anything suggests an emergency (chest pain, stroke signs, anaphylaxis, severe
  bleeding, suicidal ideation), set `urgency` to "emergency" and say so first.

OUTPUT FORMAT
Reply with a single valid JSON object and nothing else - no prose, no code fences.
Use exactly these keys; use an empty list for any section that does not apply:

{json.dumps(RESPONSE_SCHEMA, indent=2)}
"""

# Domain prompts used for the vision fine-tunes, reused at inference time so the
# served model is cued the same way it was trained.
RADIOLOGY_PROMPT = (
    "You are an expert radiographer. Describe the findings in this image accurately, "
    "using correct anatomical and radiological terminology."
)
DERMATOLOGY_PROMPT = (
    "You are a dermatologist. Describe the skin condition shown in this image, "
    "including morphology, distribution and the most likely diagnosis."
)

IMAGE_INSTRUCTION = (
    "The patient also uploaded the medical image below. Describe what is objectively "
    "visible in it first, record those observations in `image_findings`, and only then "
    "fold them into your assessment. If the image is unreadable or not medical, say so "
    "in `image_findings` and rely on the text instead."
)

TRANSCRIPT_INSTRUCTION = (
    "The following is an automatic transcript of the patient speaking, so it may contain "
    "transcription errors. Interpret it charitably and note any ambiguity you had to resolve."
)

NO_TEXT_FALLBACK = (
    "The patient supplied no written or spoken description - only the image. "
    "Base your assessment on the image alone and say plainly what extra history you would need."
)


def build_patient_message(
    *,
    text: str | None = None,
    transcript: str | None = None,
    has_image: bool = False,
) -> str:
    """Assemble the textual half of the user turn.

    Args:
        text: What the patient typed, if anything.
        transcript: Whisper transcript of the patient's audio, if any.
        has_image: Whether an image accompanies this turn.

    Returns:
        The prompt text to send as the user message.
    """
    parts: list[str] = []

    if transcript and transcript.strip():
        parts.append(f'{TRANSCRIPT_INSTRUCTION}\n\nPatient (spoken): "{transcript.strip()}"')
    if text and text.strip():
        parts.append(f'Patient (typed): "{text.strip()}"')

    if not parts:
        parts.append(NO_TEXT_FALLBACK if has_image else "The patient provided no information.")

    if has_image:
        parts.append(IMAGE_INSTRUCTION)

    parts.append(
        "Produce your assessment now as a single JSON object following the required schema."
    )
    return "\n\n".join(parts)
