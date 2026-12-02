"""Parsing of model outputs into stage, rule identifiers, and rationale."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from sleepvlm import STAGES

_FENCED = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_BRACED = re.compile(r"\{[\s\S]*\}")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


@dataclass
class StagingOutput:
    """Parsed fields of one staging output.

    Attributes:
        stage: One of `W`, `N1`, `N2`, `N3`, `R`, or `None` when parsing failed.
        rules: Cited rule identifiers.
        rationale: Free-text rationale, or `None` when absent.
        error: Reason for a parsing failure, or `None`.
    """

    stage: str | None = None
    rules: list[str] = field(default_factory=list)
    rationale: str | None = None
    error: str | None = None


def _normalize_rules(value) -> list[str]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list):
        return []
    return [str(rule).strip() for rule in value if str(rule).strip()]


def _load_json(text: str) -> dict:
    """Parse a JSON object, repairing trailing commas and typographic quotes when parsing fails."""
    straight = text.replace("“", '"').replace("”", '"')
    candidates = (text, _TRAILING_COMMA.sub(r"\1", text), straight, _TRAILING_COMMA.sub(r"\1", straight))
    for candidate in candidates[:-1]:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return json.loads(candidates[-1])


def parse_staging_output(text: str) -> StagingOutput:
    """Parse the JSON object of a staging output.

    The object may be wrapped in a fenced code block. An output without a valid
    `sleep_stage` is reported through `error`.
    """
    text = text.strip()
    fenced = _FENCED.search(text)
    braced = _BRACED.search(fenced.group(1) if fenced else text)
    if braced is None:
        return StagingOutput(error="no JSON object found")
    try:
        data = _load_json(braced.group(0))
    except json.JSONDecodeError as exc:
        return StagingOutput(error=f"invalid JSON: {exc}")
    if not isinstance(data, dict):
        return StagingOutput(error="JSON value is not an object")

    stage = data.get("sleep_stage")
    stage = stage.strip().upper() if isinstance(stage, str) else None
    if stage not in STAGES:
        return StagingOutput(error=f"invalid sleep_stage: {data.get('sleep_stage')!r}")
    rationale = data.get("reasoning_text")
    return StagingOutput(
        stage=stage,
        rules=_normalize_rules(data.get("applicable_rules")),
        rationale=rationale.strip() if isinstance(rationale, str) else None,
    )


def staging_record(window: dict, output: str) -> dict:
    """Combine a window description with a model output and its parsed fields."""
    parsed = parse_staging_output(output)
    return {
        **window,
        "output": output,
        "pred_stage": parsed.stage,
        "applicable_rules": parsed.rules,
        "reasoning_text": parsed.rationale,
        "parse_error": parsed.error,
    }
