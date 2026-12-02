"""System prompts and chat-message construction.

`sft_fine.md` is the complete staging prompt. The stored coarse and no-rules prompts
equal the output of `derive_coarse` and `derive_no_rules` applied to it.
"""

from __future__ import annotations

import re
from pathlib import Path

PROMPT_DIR = Path(__file__).parent
PROMPT_NAMES = (
    "wpt",
    "sft_fine",
    "sft_coarse",
    "sft_fine_no_rules",
    "sft_coarse_no_rules",
    "rule_audit",
)

STAGING_USER_LABELS = ("Preceding epoch N-1: ", "**Target epoch N**: ", "Subsequent epoch N+1: ")
WPT_USER_TEXT = "Analyze this 30-second PSG waveform image and estimate the band power:"


def load_prompt(name: str) -> str:
    """Return the text of a stored prompt."""
    if name not in PROMPT_NAMES:
        raise ValueError(f"Unknown prompt {name!r}; expected one of {PROMPT_NAMES}.")
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def staging_prompt_name(with_rationale: bool = True, with_rules: bool = True) -> str:
    """Return the name of the staging prompt for the requested output fields."""
    name = "sft_fine" if with_rationale else "sft_coarse"
    return name if with_rules else f"{name}_no_rules"


def staging_messages(system_prompt: str, images: list[str]) -> list[dict]:
    """Build the system and user turns for a three-epoch staging request."""
    if len(images) != 3:
        raise ValueError("A staging request takes the preceding, target, and subsequent epoch images.")
    content = []
    for label, image in zip(STAGING_USER_LABELS, images):
        content.append({"type": "text", "text": label})
        content.append({"type": "image", "image": str(image)})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def wpt_messages(system_prompt: str, image: str) -> list[dict]:
    """Build the system and user turns for a single-epoch waveform readout request."""
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": WPT_USER_TEXT},
                {"type": "image", "image": str(image)},
            ],
        },
    ]


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}.")
    return text.replace(old, new)


def _drop_line(text: str, pattern: str) -> str:
    result, count = re.subn(rf"^{pattern}.*\n", "", text, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected exactly one line matching {pattern!r}.")
    return result


def _renumber_steps(text: str) -> str:
    counter = iter(range(1, 100))
    return re.sub(r"^\d+(?=\.\s+\*\*)", lambda _: str(next(counter)), text, flags=re.MULTILINE)


def derive_coarse(prompt: str) -> str:
    """Remove the rationale instruction and output field from a staging prompt."""
    if "a detailed, precise, rule-based rationale" in prompt:
        prompt = _replace_once(prompt, "a detailed, precise, rule-based rationale", "a rule-based rationale")
    else:
        prompt = _replace_once(prompt, "a detailed, precise rationale", "a rationale")
    prompt = _replace_once(
        prompt,
        "**identify all key waveforms and features in great detail**. Your description must include: "
        "channel names, occurrence times, waveform types, frequencies, amplitude estimates.",
        "**identify all key waveforms and features in detail**, including channel names, occurrence times, "
        "waveform types, frequencies, and amplitude estimates.",
    )
    prompt = _drop_line(prompt, r"\d+\.\s+\*\*Generate the rationale\*\*:")
    prompt = _drop_line(prompt, r'  "reasoning_text":')
    return _renumber_steps(prompt)


def derive_no_rules(prompt: str) -> str:
    """Remove the scoring rules and the rule-identifier field from the fine staging prompt."""
    prompt = _replace_once(prompt, "a detailed, precise, rule-based rationale", "a detailed, precise rationale")
    prompt = _replace_once(prompt, "# 2. Background Knowledge and Rule Set", "# 2. Background Knowledge")
    prompt = _replace_once(
        prompt,
        "## B. AASM 3.0 Sleep Staging Rules\n\n"
        "All of your analysis must be based on the following official AASM Version 3 adult sleep staging rules.",
        "## B. General Principles and Waveform Definitions\n\n"
        "All of your analysis must be based on the following general scoring principles and waveform definitions.",
    )
    rules_start = prompt.index("### 2. Scoring rules for each sleep stage\n")
    rules_end = prompt.index("---\n\n# 3. Input Data")
    prompt = prompt[:rules_start] + prompt[rules_end:]
    prompt = _drop_line(prompt, r"\d+\.\s+\*\*Cite rules\*\*:")
    prompt = _drop_line(prompt, r'  "applicable_rules":')
    prompt = _replace_once(
        prompt,
        "apply the AASM Version 3 rules to logically infer",
        "synthesize these observations to logically infer",
    )
    return _renumber_steps(prompt)
