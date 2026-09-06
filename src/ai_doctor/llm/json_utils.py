"""Recovering JSON from imperfect language-model output.

Even with ``response_format={"type": "json_object"}`` a model can wrap its answer
in a code fence, prefix it with a sentence, or emit trailing commentary. These
helpers extract the first balanced JSON object from such a payload.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def _find_balanced_object(text: str) -> str | None:
    """Return the first brace-balanced ``{...}`` span, ignoring braces in strings."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def extract_json_object(payload: str) -> dict[str, Any]:
    """Parse a JSON object out of raw model output.

    Tries, in order: the whole payload, the contents of a fenced code block, and
    the first brace-balanced span anywhere in the text.

    Raises:
        ValueError: if no JSON object could be recovered.
    """
    if not payload or not payload.strip():
        raise ValueError("The model returned an empty response.")

    candidates: list[str] = [payload.strip()]

    fence = _FENCE_RE.search(payload)
    if fence:
        candidates.append(fence.group(1).strip())

    balanced = _find_balanced_object(payload)
    if balanced:
        candidates.append(balanced)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            # Some models wrap the object in a single-element array.
            return parsed[0]

    preview = payload.strip()[:200]
    raise ValueError(f"Could not parse a JSON object from the model response: {preview!r}")
