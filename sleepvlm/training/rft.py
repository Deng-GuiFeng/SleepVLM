"""Training data for rejection sampling fine-tuning (RFT): response sampling for the coarse-annotated
subjects, selection by perplexity gain, and mixing with the fine-annotated samples."""

from __future__ import annotations

import csv
import itertools
import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator, Sequence, TextIO

from tqdm import tqdm

from sleepvlm import detect_model_family
from sleepvlm.data.dataset import completed_keys, iter_windows, staging_target, window_record
from sleepvlm.inference.parser import parse_staging_output
from sleepvlm.prompts import load_prompt, staging_messages

if TYPE_CHECKING:
    from sleepvlm.inference.vllm_client import VLLMClient

PROMPT_NAME = "sft_fine"
NUM_SAMPLES = 60
TEMPERATURE = 1.0
TOP_P = 1.0
MAX_TOKENS = 1024

# Unicode blocks of non-Latin scripts; a rationale with a character from any of them is not English.
NON_LATIN_BLOCKS = (
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x3040, 0x309F),  # Hiragana
    (0x30A0, 0x30FF),  # Katakana
    (0xAC00, 0xD7AF),  # Hangul Syllables
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x0400, 0x04FF),  # Cyrillic
    (0x0600, 0x06FF),  # Arabic
    (0x0E00, 0x0E7F),  # Thai
    (0x0900, 0x097F),  # Devanagari
)
_NON_LATIN = re.compile("[" + "".join(f"{chr(first)}-{chr(last)}" for first, last in NON_LATIN_BLOCKS) + "]")
_RATIONALE_VALUE = re.compile(r'"reasoning_text"\s*:\s*"((?:[^"\\]|\\.)*)"')


def load_annotations(massex_dir: str | Path, track: str, subjects: Iterable[str]) -> dict[str, dict]:
    """Return the annotated stage and rule identifiers of every epoch, keyed by `<subject>#<epoch>`."""
    annotations = {}
    for subject in subjects:
        path = Path(massex_dir) / "annotations" / track / f"{subject}.csv"
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rules = [rule.strip() for rule in (row.get("applicable_rules") or "").split(",")]
                annotations[f"{subject}#{int(row['N'])}"] = {
                    "stage": row["Stage"],
                    "rules": [rule for rule in rules if rule],
                }
    return annotations


def sampling_targets(
    data_root: str | Path,
    massex_dir: str | Path,
    subjects: Sequence[str],
    dataset: str = "MASS-SS3",
) -> list[dict]:
    """Return the target epochs of the coarse-annotated subjects together with their annotations.

    Each target holds the window fields, with image paths relative to `data_root`, the
    annotated `stage`, and the annotated rule identifiers under `rules`.
    """
    data_root = Path(data_root)
    annotations = load_annotations(massex_dir, "coarse", subjects)
    targets = []
    for window in iter_windows(data_root / dataset / "images", dataset, subjects):
        annotation = annotations.get(window.id)
        if annotation is None or annotation["stage"] != window.stage:
            raise ValueError(f"The image of epoch {window.id} does not match the MASS-EX annotations.")
        target = window_record(window)
        target["images"] = [Path(image).relative_to(data_root).as_posix() for image in window.images]
        target["rules"] = annotation["rules"]
        targets.append(target)
    return targets


def completed_ids(path: str | Path) -> set[str]:
    """Return the identifiers stored in an output file, removing an incomplete final line."""
    return {key[0] for key in completed_keys(path)}


def _append(handle: TextIO, record: dict) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def sample_responses(
    client: VLLMClient,
    targets: Sequence[dict],
    data_root: str | Path,
    output_path: str | Path,
    num_samples: int = NUM_SAMPLES,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    max_tokens: int = MAX_TOKENS,
    num_workers: int = 8,
) -> int:
    """Sample responses for every target epoch and append them to `output_path`.

    Each stored record is the target extended by the raw responses under `outputs`.
    Epochs already present in the file are skipped.

    Returns:
        Number of epochs sampled by this call.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = completed_ids(output_path)
    pending = [target for target in targets if target["id"] not in done]
    system_prompt = load_prompt(PROMPT_NAME)

    def request(target: dict) -> list[str]:
        images = [str(Path(data_root) / image) for image in target["images"]]
        result = client.complete(
            staging_messages(system_prompt, images),
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            n=num_samples,
        )
        return result["outputs"]

    with (
        open(output_path, "a", encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=num_workers) as pool,
    ):
        responses = tqdm(pool.map(request, pending), total=len(pending), desc="Sampling")
        for target, outputs in zip(pending, responses):
            _append(handle, {**target, "outputs": outputs})
    return len(pending)


def iter_candidates(path: str | Path, num_shards: int = 1, shard_index: int = 0) -> Iterator[dict]:
    """Yield the sampled records of one shard; the shards partition the file by line position."""
    with open(path, encoding="utf-8") as handle:
        for line in itertools.islice(handle, shard_index, None, num_shards):
            yield json.loads(line)


def is_english(text: str) -> bool:
    """Return whether `text` is non-empty and free of characters from non-Latin scripts."""
    return bool(text.strip()) and _NON_LATIN.search(text) is None


def is_eligible(output: str, stage: str, rules: Iterable[str]) -> bool:
    """Return whether a sampled response qualifies as a training target.

    The response must parse into a stage, rule identifiers, and a rationale; its stage
    and its set of rule identifiers must equal the annotation; and its rationale must
    be written entirely in English.
    """
    parsed = parse_staging_output(output)
    return (
        parsed.error is None
        and bool(parsed.rules)
        and bool(parsed.rationale)
        and parsed.stage == stage
        and set(parsed.rules) == set(rules)
        and is_english(parsed.rationale)
    )


def rationale_char_span(output: str) -> tuple[int, int] | None:
    """Return the character span of the rationale string inside a response, without its quotes."""
    match = _RATIONALE_VALUE.search(output)
    return match.span(1) if match else None


def rationale_token_span(
    offsets: Sequence[tuple[int, int]],
    char_span: tuple[int, int],
) -> tuple[int, int] | None:
    """Return the half-open range of tokens that end within a character span.

    Args:
        offsets: `(start, end)` character offsets of the tokens of a text.
        char_span: `(start, end)` character span within the same text.
    """
    start, end = char_span
    inside = [index for index, (_, token_end) in enumerate(offsets) if start < token_end <= end]
    return (inside[0], inside[-1] + 1) if inside else None


def rationale_positions(
    input_ids: Sequence[int],
    response_ids: Sequence[int],
    token_span: tuple[int, int],
    end_of_turn_id: int,
) -> tuple[int, int]:
    """Return the half-open range of positions of the rationale tokens in a tokenized conversation.

    The conversation ends with the response as the assistant turn, closed by the last
    end-of-turn token; `token_span` is the range of the rationale tokens within the response.
    """
    end = max(position for position, token in enumerate(input_ids) if token == end_of_turn_id)
    start = end - len(response_ids)
    if start < 0 or list(input_ids[start:end]) != list(response_ids):
        raise ValueError("Response tokens do not align with the tokenized conversation.")
    return start + token_span[0], start + token_span[1]


def select_response(gains: Sequence[float | None]) -> int | None:
    """Return the index of the smallest perplexity gain, the first one on ties.

    Entries that are `None` or not finite are skipped; `None` is returned when no
    entry remains.
    """
    best = None
    for index, gain in enumerate(gains):
        if gain is None or not math.isfinite(gain):
            continue
        if best is None or gain < gains[best]:
            best = index
    return best


@dataclass
class _Candidate:
    index: int
    text: str
    token_ids: list[int]
    span: tuple[int, int]


class PerplexityGainScorer:
    """Perplexity gain of sampled rationales under teacher forcing.

    The gain of a response is the perplexity of its rationale tokens given the system
    prompt and the three epoch images, minus their perplexity given the system prompt
    alone. In both cases the response forms the assistant turn.

    Args:
        model_path: Model directory of the checkpoint that generated the responses.
        batch_size: Number of sequences per forward pass.
        device_map: Device placement of the model.
    """

    def __init__(self, model_path: str | Path, batch_size: int = 8, device_map: str | dict = "auto"):
        from sleepvlm.inference.hf_infer import load_model, load_processor
        from sleepvlm.training.collator import END_OF_TURN

        self.family = detect_model_family(model_path)
        self.processor = load_processor(model_path, self.family)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "right"
        self.end_of_turn = END_OF_TURN
        self.end_of_turn_id = self.tokenizer.convert_tokens_to_ids(END_OF_TURN)
        self.model = load_model(model_path, device_map=device_map).eval()
        self.system_prompt = load_prompt(PROMPT_NAME)
        self.batch_size = batch_size

    def gains(self, images: Sequence[str], responses: Sequence[str]) -> list[float | None]:
        """Return the perplexity gain of each response to one target epoch.

        Args:
            images: Paths of the preceding, target, and subsequent epoch images.
            responses: Sampled responses to this epoch.

        Returns:
            One gain per response; `None` where no rationale tokens are found in the text.
        """
        messages = staging_messages(self.system_prompt, list(images))
        full_context = self._context(messages)
        text_context = self._context(messages[:1])
        candidates = [
            candidate
            for index, response in enumerate(responses)
            if (candidate := self._locate(index, response.strip())) is not None
        ]
        candidates.sort(key=lambda candidate: len(candidate.token_ids))

        gains: list[float | None] = [None] * len(responses)
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            full = self._perplexities(full_context, batch)
            text = self._perplexities(text_context, batch)
            for candidate, ppl_full, ppl_text in zip(batch, full, text):
                gains[candidate.index] = ppl_full - ppl_text
        return gains

    def _context(self, messages: list[dict]) -> tuple[str, list]:
        from sleepvlm.inference.hf_infer import load_images, render_prompt

        return render_prompt(self.processor, messages, self.family), load_images(messages, self.family)

    def _locate(self, index: int, text: str) -> _Candidate | None:
        char_span = rationale_char_span(text)
        if char_span is None:
            return None
        encoding = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        span = rationale_token_span(encoding["offset_mapping"], char_span)
        if span is None:
            return None
        return _Candidate(index, text, encoding["input_ids"], span)

    def _perplexities(self, context: tuple[str, list], batch: Sequence[_Candidate]) -> list[float]:
        import torch
        import torch.nn.functional as F

        prompt, images = context
        inputs = self.processor(
            text=[prompt + candidate.text + self.end_of_turn + "\n" for candidate in batch],
            images=[images] * len(batch) if images else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        input_ids = inputs["input_ids"]
        perplexities = []
        with torch.inference_mode():
            hidden_states = self.model.model(**inputs, use_cache=False)[0]
            for row, candidate in enumerate(batch):
                first, last = rationale_positions(
                    input_ids[row].tolist(), candidate.token_ids, candidate.span, self.end_of_turn_id
                )
                logits = self.model.lm_head(hidden_states[row, first - 1 : last - 1]).float()
                nll = F.cross_entropy(logits, input_ids[row, first:last].to(logits.device))
                perplexities.append(math.exp(nll.item()))
        return perplexities


def select_for_epoch(scorer: PerplexityGainScorer, record: dict, data_root: str | Path) -> dict:
    """Score the eligible responses of one epoch and select the one with the smallest gain.

    Returns:
        The record without its `outputs`, extended by `gains` (one entry per response,
        `None` where the response was not scored), `selected` (index of the selected
        response), and `output` (its text). The last two are `None` when no response
        is eligible.
    """
    outputs = record["outputs"]
    eligible = [
        index for index, output in enumerate(outputs) if is_eligible(output, record["stage"], record["rules"])
    ]
    gains: list[float | None] = [None] * len(outputs)
    if eligible:
        images = [str(Path(data_root) / image) for image in record["images"]]
        scored = scorer.gains(images, [outputs[index] for index in eligible])
        for index, gain in zip(eligible, scored):
            gains[index] = gain
    selected = select_response(gains)
    result = {key: value for key, value in record.items() if key != "outputs"}
    result.update(gains=gains, selected=selected, output=None if selected is None else outputs[selected])
    return result


def select_responses(
    scorer: PerplexityGainScorer,
    candidates: Iterable[dict],
    data_root: str | Path,
    output_path: str | Path,
) -> int:
    """Run the selection for every sampled record and append the results to `output_path`.

    Epochs already present in the file are skipped.

    Returns:
        Number of epochs processed by this call.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = completed_ids(output_path)
    count = 0
    with open(output_path, "a", encoding="utf-8") as handle:
        for record in tqdm(candidates, desc="Selecting"):
            if record["id"] in done:
                continue
            _append(handle, select_for_epoch(scorer, record, data_root))
            count += 1
    return count


def rft_record(selection: dict, system_prompt: str) -> dict:
    """Return the training sample of a selected response in the format of a fine-annotated sample."""
    parsed = parse_staging_output(selection["output"])
    target = staging_target(parsed.stage, parsed.rules, parsed.rationale)
    messages = staging_messages(system_prompt, selection["images"])
    messages.append({"role": "assistant", "content": f"```json\n{target}\n```"})
    return {"id": selection["id"], "track": "rft", "messages": messages}


def mix_records(selections: Iterable[dict], fine_records: Iterable[dict], seed: int = 42) -> list[dict]:
    """Combine the selected responses with the fine-annotated samples in shuffled order.

    Args:
        selections: Records written by the selection; those without a selected response
            are left out.
        fine_records: Fine-annotated training samples.
        seed: Seed of the shuffle.

    Returns:
        Training samples, each included once.
    """
    system_prompt = load_prompt(PROMPT_NAME)
    selected = sorted(
        (selection for selection in selections if selection["output"] is not None),
        key=lambda selection: (selection["recording"], selection["epoch"]),
    )
    records = list(fine_records) + [rft_record(selection, system_prompt) for selection in selected]
    repeated = sorted(key for key, count in Counter(record["id"] for record in records).items() if count > 1)
    if repeated:
        raise ValueError(f"Samples included more than once: {', '.join(repeated[:5])}")
    random.Random(seed).shuffle(records)
    return records
