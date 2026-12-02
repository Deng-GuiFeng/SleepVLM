"""Attention analysis: attention from the tokens of located phrases to the waveform images, compared
between the image region a phrase refers to and a control condition."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from sleepvlm import STAGES, detect_model_family
from sleepvlm.analysis.events import (
    K_COMPLEX,
    KC_HALF_WINDOW_S,
    REM,
    SLOW_WAVE,
    detect_events,
    events_path,
)
from sleepvlm.data.dataset import read_jsonl, write_jsonl
from sleepvlm.data.filters import CHANNELS, EPOCH_SECONDS
from sleepvlm.data.renderer import IMAGE_HEIGHT
from sleepvlm.evaluation.stats import add_holm_correction, paired_comparison
from sleepvlm.prompts import load_prompt, staging_messages


class Feature(NamedTuple):
    """A waveform feature named in rationales.

    Attributes:
        name: Display name.
        pattern: Case-insensitive pattern of its mentions.
        channels: Channels on which the feature is scored.
    """

    name: str
    pattern: re.Pattern[str]
    channels: tuple[str, ...]


def _feature(name: str, pattern: str, *channels: str) -> Feature:
    return Feature(name, re.compile(pattern, re.IGNORECASE), channels)


FEATURES = {
    "alpha": _feature("Alpha rhythm", r"alpha rhythm|posterior dominant rhythm", "O2"),
    "vertex": _feature("Vertex sharp waves", r"vertex (?:sharp )?waves?|\bV[- ]waves?", "C4"),
    "spindle": _feature("Sleep spindles", r"(?:sleep )?spindles?", "C4"),
    "k_complex": _feature("K complexes", r"K[- ]complex(?:es)?", "F4"),
    "slow_wave": _feature("Slow waves", r"slow[- ]waves?(?: activity)?", "F4"),
    "lamf": _feature(
        "LAMF activity",
        r"low[- ]amplitude,? mixed[- ]frequency(?: \(LAMF\))?(?: activity)?|\bLAMF\b(?: activity)?"
        r"|theta (?:activity|waves?|rhythm)",
        "F4", "C4", "O2",
    ),
    "blink": _feature("Eye blinks", r"(?:eye )?blinks?", "LOC", "ROC"),
    "rem": _feature("REMs", r"rapid eye movements?(?: \(REMs?\))?|\bREMs\b", "LOC", "ROC"),
    "sem": _feature("SEMs", r"slow eye movements?(?: \(SEMs?\))?|\bSEMs\b", "LOC", "ROC"),
    "chin": _feature("Chin EMG tone", r"chin EMG(?: tone)?|muscle tone|EMG tone", "Chin"),
}
STAGE_CHANNELS = {
    "W": ("O2",),
    "N1": ("F4", "C4", "O2"),
    "N2": ("F4", "C4"),
    "N3": ("F4",),
    "R": ("LOC", "ROC", "Chin"),
}
# Features with a detected event type of the same name, and the channels read along the time axis.
TEMPORAL_CHANNELS = {K_COMPLEX: ("F4", "C4"), SLOW_WAVE: ("F4", "C4"), REM: ("LOC", "ROC")}

# A mention is negated when a cue precedes it in the same clause of its sentence, or follows it
# within `NEGATION_AFTER_CHARS` characters before the next comma, semicolon, or colon.
NEGATION_BEFORE = re.compile(
    r"\b(?:no|not|without|absent|absence|lack(?:s|ing|ed)?|neither|nor|none|rather than|instead of|"
    r"rul(?:e|es|ed|ing) out|exclud\w*|fail\w*|devoid|free of|never|cannot)\b|n't",
    re.IGNORECASE,
)
NEGATION_AFTER = re.compile(r"\b(?:absent|not|no longer|lacking|missing|none)\b", re.IGNORECASE)
NEGATION_AFTER_CHARS = 45
CLAUSE_BREAK = re.compile(r";|\b(?:but|while|whereas|although|though|however)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r'(?<=[A-Za-z0-9\)%\]"])\.\s+(?=[A-Z(])')
_PARENTHESIZED = re.compile(r"\([^)]*\)")
_PUNCTUATION = re.compile(r"[,;:]")

_DASH = r"[-\u2011\u2013\u2212]"
ADJACENT_PATTERNS = {
    "preceding": re.compile(
        rf"preceding epoch|previous epoch|epoch N\s*{_DASH}\s*1|\bN\s*{_DASH}\s*1\b", re.IGNORECASE
    ),
    "subsequent": re.compile(
        r"subsequent epoch|following epoch|next epoch|epoch N\s*\+\s*1|\bN\s*\+\s*1\b", re.IGNORECASE
    ),
}
# Position of the referenced image among the preceding, target, and subsequent epoch images.
ADJACENT_IMAGES = {"preceding": 0, "subsequent": 2}

_RATIONALE_OPEN = re.compile(r'"reasoning_text"\s*:\s*"')
# End of the rationale string: the quote that is followed by the `applicable_rules` field.
RATIONALE_END = re.compile(r'"\s*,\s*"applicable_rules"')
_STAGE_FIELD = re.compile(r'"sleep_stage"\s*:\s*"\s*(' + "|".join(STAGES) + r")\b")

MODEL_FAMILY = "qwen2_5_vl"
IMAGE_TOKEN = "<|image_pad|>"
GRID_ROWS, GRID_COLUMNS = 8, 16
N_IMAGE_TOKENS = GRID_ROWS * GRID_COLUMNS
# Smallest divisor used when attention is normalized to shares.
MIN_MASS = 1e-20

COLUMN_SECONDS = EPOCH_SECONDS / GRID_COLUMNS
COLUMN_EDGES_S = np.arange(GRID_COLUMNS + 1) * COLUMN_SECONDS
COLUMN_CENTERS_S = (np.arange(GRID_COLUMNS) + 0.5) * COLUMN_SECONDS
CURVE_EDGES_S = np.arange(-15.0, 16.0, 1.0)

N_RESAMPLES = 1000
SEED = 42
PHRASE_COLUMNS = ("id", "dataset", "recording", "epoch", "phrase", "n_tokens")
_EPOCH_KEYS = ["dataset", "recording", "epoch"]


def _row_to_channel() -> np.ndarray:
    """Fraction of each grid row that lies in each of the six equal-height channel bands."""
    row_height = IMAGE_HEIGHT / GRID_ROWS
    band_height = IMAGE_HEIGHT / len(CHANNELS)
    weights = np.zeros((GRID_ROWS, len(CHANNELS)))
    for row in range(GRID_ROWS):
        for band in range(len(CHANNELS)):
            top = max(row * row_height, band * band_height)
            bottom = min((row + 1) * row_height, (band + 1) * band_height)
            weights[row, band] = max(bottom - top, 0.0) / row_height
    return weights


ROW_TO_CHANNEL = _row_to_channel()


def rationale_span(output: str) -> tuple[int, int] | None:
    """Return the character span of the rationale string in a staging output, or `None` without one.

    The span starts after the opening quote of the `reasoning_text` field and ends at the
    `applicable_rules` field, or at the end of the output when that field does not follow.
    """
    opening = _RATIONALE_OPEN.search(output)
    if opening is None:
        return None
    closing = RATIONALE_END.search(output, opening.end())
    return opening.end(), closing.start() if closing else len(output)


def _sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in SENTENCE_END.finditer(text):
        spans.append((start, match.start() + 1))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _is_negated(text: str, sentence: tuple[int, int], start: int, end: int) -> bool:
    before = text[sentence[0] : start]
    breaks = list(CLAUSE_BREAK.finditer(before))
    if breaks:
        before = before[breaks[-1].end() :]
    if NEGATION_BEFORE.search(before):
        return True
    after = _PARENTHESIZED.sub("", text[end : min(sentence[1], end + NEGATION_AFTER_CHARS)])
    return bool(NEGATION_AFTER.search(_PUNCTUATION.split(after)[0]))


def affirmed_features(text: str) -> dict[str, tuple[int, int]]:
    """Return the character span of the first affirmative mention of each feature in a rationale.

    Mentions are matched sentence by sentence; negated mentions are passed over. Features
    without an affirmative mention are absent from the result.
    """
    spans: dict[str, tuple[int, int]] = {}
    for sentence in _sentences(text):
        for key, feature in FEATURES.items():
            if key in spans:
                continue
            for match in feature.pattern.finditer(text[sentence[0] : sentence[1]]):
                start, end = sentence[0] + match.start(), sentence[0] + match.end()
                if not _is_negated(text, sentence, start, end):
                    spans[key] = (start, end)
                    break
    return {key: spans[key] for key in FEATURES if key in spans}


def adjacent_references(text: str) -> dict[str, tuple[int, int]]:
    """Return the character spans of the first references to the preceding and subsequent epochs."""
    matches = {key: pattern.search(text) for key, pattern in ADJACENT_PATTERNS.items()}
    return {key: match.span() for key, match in matches.items() if match}


def locate_phrases(output: str) -> dict[str, tuple[int, int]]:
    """Return the character span of every located phrase in a staging output.

    Phrases are named `feature:<key>` (first affirmative mention of a feature in the
    rationale), `adjacent:preceding` and `adjacent:subsequent` (first reference to an
    adjacent epoch in the rationale), and `stage:<label>` (value of the `sleep_stage` field,
    matched as one of the five upper-case stage labels).
    """
    spans: dict[str, tuple[int, int]] = {}
    region = rationale_span(output)
    if region is not None:
        rationale = output[region[0] : region[1]]
        located = {f"feature:{key}": span for key, span in affirmed_features(rationale).items()}
        located.update({f"adjacent:{key}": span for key, span in adjacent_references(rationale).items()})
        spans.update({name: (region[0] + start, region[0] + end) for name, (start, end) in located.items()})
    label = _STAGE_FIELD.search(output)
    if label:
        spans[f"stage:{label.group(1)}"] = label.span(1)
    return spans


def phrase_tokens(offsets: Sequence[tuple[int, int]], span: tuple[int, int]) -> list[int]:
    """Return the indices of the tokens whose character offsets overlap a character span."""
    return [index for index, (start, end) in enumerate(offsets) if start < span[1] and end > span[0]]


class AttentionExtractor:
    """Reads the attention from the output tokens of a staging model to its image tokens.

    The stored output of an epoch is appended to its prompt as the assistant turn and passed
    through the model once. The attention of an output token is read at the position that
    predicts it and averaged over the attention heads and the decoder layers.

    Args:
        model_path: Model directory of the `qwen2_5_vl` family.
        prompt: Name of the staging prompt that produced the outputs.
        device: Device that holds the model.
    """

    def __init__(self, model_path: str | Path, prompt: str = "sft_fine", device: str = "cuda:0"):
        from sleepvlm.inference.hf_infer import load_model, load_processor

        family = detect_model_family(model_path)
        if family != MODEL_FAMILY:
            raise ValueError(f"Attention extraction supports {MODEL_FAMILY} models, not {family}.")
        self.processor = load_processor(model_path, family)
        self.model = load_model(model_path, attn_implementation="eager", device_map={"": device}).eval()
        self.model.requires_grad_(False)
        self.system_prompt = load_prompt(prompt)
        self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        self.layers = self.model.model.language_model.layers
        self._state: dict[str, Any] = {}
        for layer in self.layers:
            layer.self_attn.register_forward_hook(self._accumulate)

    def _accumulate(self, module: Any, args: tuple, output: tuple) -> None:
        """Add the head-averaged attention of one layer."""
        import torch

        state = self._state
        rows = output[1][0].index_select(1, state["queries"]).float().mean(0)
        current = rows.index_select(1, state["images"][1])
        mass = torch.stack([rows.index_select(1, positions).sum(1) for positions in state["images"]], 1)
        state["maps"] = state["maps"] + current
        state["image_mass"] = state["image_mass"] + mass
        state["n_layers"] += 1

    def token_attention(self, output: str, images: Sequence[str]) -> tuple[np.ndarray, np.ndarray, list]:
        """Run one forward pass over a prompt followed by its stored output.

        Args:
            output: Stored model output.
            images: Paths of the preceding, target, and subsequent epoch images.

        Returns:
            `(maps, image_mass, offsets)`: per output token, the attention on the 128 image
            tokens of the target epoch (8 x 16 grid in row-major order), the attention
            mass on each of the three images, and the character offsets in `output`.
        """
        import torch

        from sleepvlm.inference.hf_infer import load_images, render_prompt

        messages = staging_messages(self.system_prompt, list(images))
        inputs = self.processor(
            text=[render_prompt(self.processor, messages, MODEL_FAMILY)],
            images=load_images(messages, MODEL_FAMILY),
            return_tensors="pt",
        )
        encoded = self.processor.tokenizer(output, add_special_tokens=False, return_offsets_mapping=True)
        prompt_ids = inputs["input_ids"]
        n_prompt, n_output = prompt_ids.shape[1], len(encoded["input_ids"])
        output_ids = torch.tensor([encoded["input_ids"]], dtype=prompt_ids.dtype)

        positions = (prompt_ids[0] == self.image_token_id).nonzero().flatten().numpy()
        runs = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
        if [len(run) for run in runs] != [N_IMAGE_TOKENS] * 3:
            raise ValueError(
                f"Expected three images of {N_IMAGE_TOKENS} tokens each, found {[len(run) for run in runs]}."
            )

        device = self.model.device
        input_ids = torch.cat([prompt_ids, output_ids], dim=1).to(device)
        self._state = {
            "queries": torch.arange(n_prompt - 1, n_prompt - 1 + n_output, device=device),
            "images": [torch.as_tensor(run, device=device) for run in runs],
            "maps": torch.zeros(n_output, N_IMAGE_TOKENS, device=device),
            "image_mass": torch.zeros(n_output, len(runs), device=device),
            "n_layers": 0,
        }
        with torch.no_grad():
            self.model.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values=inputs["pixel_values"].to(device, self.model.dtype),
                image_grid_thw=inputs["image_grid_thw"].to(device),
                use_cache=False,
                return_dict=True,
            )
        state, n_layers = self._state, len(self.layers)
        if state["n_layers"] != n_layers:
            raise RuntimeError(f"Attention was read from {state['n_layers']} of {n_layers} layers.")
        maps = (state["maps"] / n_layers).cpu().numpy().astype(np.float32)
        image_mass = (state["image_mass"] / n_layers).cpu().numpy().astype(np.float32)
        return maps, image_mass, [tuple(offset) for offset in encoded["offset_mapping"]]

    def extract(self, record: dict) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray]:
        """Read the attention of the phrases located in the output of one inference record.

        Returns:
            `(phrases, maps, image_mass)`: the name and token count of every located
            phrase, with its attention map `(n, 128)` and image masses `(n, 3)` averaged
            over the phrase tokens.
        """
        spans = locate_phrases(record["output"])
        if not spans:
            return [], np.zeros((0, N_IMAGE_TOKENS), np.float32), np.zeros((0, 3), np.float32)
        token_maps, token_mass, offsets = self.token_attention(record["output"], record["images"])
        tokens = {name: phrase_tokens(offsets, span) for name, span in spans.items()}
        tokens = {name: indices for name, indices in tokens.items() if indices}
        phrases = [(name, len(indices)) for name, indices in tokens.items()]
        maps = np.array([token_maps[indices].mean(axis=0) for indices in tokens.values()], np.float32)
        image_mass = np.array([token_mass[indices].mean(axis=0) for indices in tokens.values()], np.float32)
        return phrases, maps.reshape(-1, N_IMAGE_TOKENS), image_mass.reshape(-1, 3)


def attention_path(attention_dir: str | Path, dataset: str, recording: str) -> Path:
    """Return the attention array file of a recording."""
    return Path(attention_dir) / dataset / f"{recording}.npz"


def save_attention(
    path: str | Path,
    phrases: Iterable[dict],
    maps: np.ndarray,
    image_mass: np.ndarray,
    epochs: Sequence[int],
) -> None:
    """Write the phrase table and attention arrays of one recording (layout in `extract_attention`)."""
    path = Path(path)
    path.unlink(missing_ok=True)
    write_jsonl(path.with_suffix(".jsonl"), phrases)
    partial = path.with_suffix(".part")
    with open(partial, "wb") as handle:
        np.savez_compressed(
            handle,
            maps=maps.astype(np.float32),
            image_mass=image_mass.astype(np.float32),
            epochs=np.asarray(epochs, dtype=np.int64),
        )
    os.replace(partial, path)


def stored_epochs(path: str | Path) -> set[int]:
    """Return the epochs covered by the attention file of a recording; empty without a file."""
    if not Path(path).exists():
        return set()
    with np.load(path) as arrays:
        return set(arrays["epochs"].tolist())


def extract_attention(
    records: Iterable[dict],
    model_path: str | Path,
    attention_dir: str | Path,
    prompt: str = "sft_fine",
    device: str = "cuda:0",
) -> int:
    """Extract the phrase attention of inference records and write one file pair per recording.

    For every recording, `<attention_dir>/<dataset>/<recording>.jsonl` lists the located
    phrases in epoch order, one JSON object per line:

        id, dataset, recording, epoch   the epoch, as in the inference record
        phrase                          `feature:<key>`, `stage:<label>`, `adjacent:preceding`,
                                        or `adjacent:subsequent`
        n_tokens                        number of tokens of the phrase

    and `<attention_dir>/<dataset>/<recording>.npz` holds, with one row per line of that file
    in `maps` and `image_mass`:

        maps         float32 `(n, 128)`   attention on the image tokens of the target epoch,
                                          an 8 x 16 grid in row-major order
        image_mass   float32 `(n, 3)`     attention mass on the preceding, target, and
                                          subsequent epoch images
        epochs       int64 `(m,)`         epochs passed through the model

    Values are averaged over the phrase tokens, the decoder layers, and the attention heads.
    Records without a parsed stage are left out. A recording whose files cover all of its
    given epochs is skipped.

    Returns:
        Number of epochs passed through the model.
    """
    by_recording: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        if record.get("pred_stage") in STAGES:
            by_recording.setdefault((record["dataset"], record["recording"]), []).append(record)
    pending = {
        key: sorted(group, key=lambda record: record["epoch"])
        for key, group in by_recording.items()
        if not {record["epoch"] for record in group} <= stored_epochs(attention_path(attention_dir, *key))
    }
    if not pending:
        return 0

    extractor = AttentionExtractor(model_path, prompt=prompt, device=device)
    n_epochs = sum(len(group) for group in pending.values())
    with tqdm(total=n_epochs, desc="Attention") as progress:
        for (dataset, recording), group in pending.items():
            table, maps, image_mass = [], [], []
            for record in group:
                phrases, record_maps, record_mass = extractor.extract(record)
                epoch = {key: record[key] for key in ("id", "dataset", "recording", "epoch")}
                table.extend({**epoch, "phrase": name, "n_tokens": n_tokens} for name, n_tokens in phrases)
                maps.append(record_maps)
                image_mass.append(record_mass)
                progress.update()
            save_attention(
                attention_path(attention_dir, dataset, recording),
                table,
                np.concatenate(maps),
                np.concatenate(image_mass),
                [record["epoch"] for record in group],
            )
    return n_epochs


def load_attention(attention_dir: str | Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Read the attention files of all recordings under `attention_dir`.

    Returns:
        `(phrases, maps, image_mass)`: the phrase table with the columns `PHRASE_COLUMNS`
        and the row-aligned arrays of shape `(n, 128)` and `(n, 3)`.
    """
    tables, maps, image_mass = [], [], []
    for path in sorted(Path(attention_dir).glob("*/*.npz")):
        rows = read_jsonl(path.with_suffix(".jsonl"))
        if not rows:
            continue
        tables.append(pd.DataFrame(rows, columns=list(PHRASE_COLUMNS)))
        with np.load(path) as arrays:
            maps.append(arrays["maps"])
            image_mass.append(arrays["image_mass"])
    if not tables:
        raise FileNotFoundError(f"No attention files found under {attention_dir}.")
    return pd.concat(tables, ignore_index=True), np.concatenate(maps), np.concatenate(image_mass)


def load_events(data_root: str | Path, recordings: Iterable[tuple[str, str]]) -> pd.DataFrame:
    """Read the event tables `<data_root>/<dataset>/events/<recording>.parquet` of recordings.

    Args:
        data_root: Root of the preprocessed datasets.
        recordings: `(dataset, recording)` pairs.

    Returns:
        One table with the event columns and the added columns `dataset` and `recording`.
        Recordings without an event table contribute no rows.

    Raises:
        FileNotFoundError: None of the recordings has an event table.
    """
    tables = []
    for dataset, recording in recordings:
        path = events_path(Path(data_root) / dataset, recording)
        if path.exists():
            tables.append(pd.read_parquet(path).assign(dataset=dataset, recording=recording))
    if not tables:
        raise FileNotFoundError(f"No event tables found under {data_root}.")
    return pd.concat(tables, ignore_index=True)


def _normalize(mass: np.ndarray) -> np.ndarray:
    """Scale every row to sum to one; rows without mass stay zero."""
    return mass / np.clip(mass.sum(axis=1, keepdims=True), MIN_MASS, None)


def channel_shares(maps: np.ndarray) -> np.ndarray:
    """Share of the attention on the target-epoch image that falls on each of the six channels.

    Grid rows are divided among the channel bands in proportion to their vertical overlap.

    Args:
        maps: Attention on the image tokens, shape `(n, 128)`.

    Returns:
        Array of shape `(n, 6)` in the order of `CHANNELS`; rows sum to one.
    """
    rows = np.asarray(maps).reshape(-1, GRID_ROWS, GRID_COLUMNS).sum(axis=2)
    return _normalize(rows @ ROW_TO_CHANNEL)


def column_shares(maps: np.ndarray, channels: Sequence[str]) -> np.ndarray:
    """Distribution over the 16 grid columns of the attention on the given channels.

    Returns:
        Array of shape `(n, 16)`; rows sum to one. Each column spans `COLUMN_SECONDS`.
    """
    weights = ROW_TO_CHANNEL[:, [CHANNELS.index(channel) for channel in channels]].sum(axis=1)
    grids = np.asarray(maps).reshape(-1, GRID_ROWS, GRID_COLUMNS)
    return _normalize((grids * weights[None, :, None]).sum(axis=1))


def window_weights(start_s: np.ndarray | float, end_s: np.ndarray | float) -> np.ndarray:
    """Fraction of every grid column covered by the time window from `start_s` to `end_s`.

    Returns:
        Array of shape `(..., 16)` for inputs of shape `(...)`.
    """
    start = np.asarray(start_s, dtype=np.float64)[..., None]
    end = np.asarray(end_s, dtype=np.float64)[..., None]
    overlap = np.minimum(end, COLUMN_EDGES_S[1:]) - np.maximum(start, COLUMN_EDGES_S[:-1])
    return np.clip(overlap, 0.0, None) / COLUMN_SECONDS


def described_windows(events: pd.DataFrame) -> pd.DataFrame:
    """Time window of the largest-amplitude event of each type in each epoch.

    A K complex spans `KC_HALF_WINDOW_S` on either side of its negative peak; other
    events span their start to their end, limited to the epoch.

    Args:
        events: Events with the columns `dataset`, `recording`, `epoch`, `type`,
            `start_s`, `end_s`, `amplitude_uv`, and `peak_s`; times in seconds from the
            epoch start.

    Returns:
        Table with the columns `dataset`, `recording`, `epoch`, `type`, `start_s`, `end_s`.
    """
    keys = [*_EPOCH_KEYS, "type"]
    events = events.dropna(subset=["amplitude_uv"]).reset_index(drop=True)
    largest = events.loc[events.groupby(keys, sort=False)["amplitude_uv"].idxmax()]
    peaked = (largest["type"] == K_COMPLEX).to_numpy()
    peak = largest["peak_s"].to_numpy(dtype=np.float64)
    start = largest["start_s"].to_numpy(dtype=np.float64)
    end = np.minimum(largest["end_s"].to_numpy(dtype=np.float64), EPOCH_SECONDS)
    windows = largest[keys].reset_index(drop=True)
    windows["start_s"] = np.where(peaked, peak - KC_HALF_WINDOW_S, start)
    windows["end_s"] = np.where(peaked, peak + KC_HALF_WINDOW_S, end)
    return windows


def recording_codes(phrases: pd.DataFrame) -> np.ndarray:
    """Number the recordings of a phrase table in the sorted order of `<dataset>/<recording>`."""
    keys = phrases["dataset"].astype(str) + "/" + phrases["recording"].astype(str)
    return pd.factorize(keys, sort=True)[0]


def phrase_channel_shares(names: np.ndarray, shares: np.ndarray, recordings: np.ndarray) -> dict:
    """Mean channel shares of the target-epoch attention while each feature or stage label is written.

    Shares are averaged within recordings and then across recordings.

    Args:
        names: Phrase name of every row of the phrase table.
        shares: Channel shares of every row, shape `(n, 6)`.
        recordings: Recording code of every row of the phrase table.

    Returns:
        `{phrase: {channel: share}}` for the ten features and five stage labels; `None`
        for a phrase that never occurs.
    """
    n_recordings = int(recordings.max()) + 1
    matrix = {}
    for name in [*(f"feature:{key}" for key in FEATURES), *(f"stage:{stage}" for stage in STAGE_CHANNELS)]:
        rows = np.flatnonzero(names == name)
        if not len(rows):
            matrix[name] = None
            continue
        means = [
            np.nanmean(_recording_means(recordings[rows], shares[rows, column], n_recordings))
            for column in range(len(CHANNELS))
        ]
        matrix[name] = dict(zip(CHANNELS, map(float, means)))
    return matrix


class Contrast(NamedTuple):
    """Phrase-level values of the target and control conditions of one comparison.

    `target_rows` and `control_rows` are the rows of the phrase table that the values
    belong to.
    """

    target_rows: np.ndarray
    target: np.ndarray
    control_rows: np.ndarray
    control: np.ndarray


def channel_contrasts(names: np.ndarray, shares: np.ndarray) -> dict[str, Contrast]:
    """Contrast the share of attention on the relevant channels of each feature and stage label.

    The target is the share while the phrase is written; the control is the share on the
    same channels while phrases of the same kind with non-overlapping relevant channels
    are written.

    Args:
        names: Phrase name of every row of the phrase table.
        shares: Channel shares of every row, shape `(n, 6)`.
    """
    contrasts = {}
    kinds = {"feature": {key: feature.channels for key, feature in FEATURES.items()}, "stage": STAGE_CHANNELS}
    for kind, relevant in kinds.items():
        rows = {key: np.flatnonzero(names == f"{kind}:{key}") for key in relevant}
        for key, channels in relevant.items():
            others = [other for other in relevant if not set(relevant[other]) & set(channels)]
            columns = [CHANNELS.index(channel) for channel in channels]
            control_rows = np.sort(np.concatenate([rows[other] for other in others]))
            contrasts[f"{kind}:{key}"] = Contrast(
                rows[key],
                shares[rows[key]][:, columns].sum(axis=1),
                control_rows,
                shares[control_rows][:, columns].sum(axis=1),
            )
    return contrasts


def cross_epoch_contrasts(names: np.ndarray, image_mass: np.ndarray) -> dict[str, Contrast]:
    """Contrast the share of three-image attention on an adjacent image between the two references.

    The target is the share on the referenced image; the control is the share on the same
    image while the other adjacent epoch is referenced.
    """
    shares = _normalize(image_mass)
    rows = {key: np.flatnonzero(names == f"adjacent:{key}") for key in ADJACENT_IMAGES}
    contrasts = {}
    for key, image in ADJACENT_IMAGES.items():
        target = rows[key]
        control = next(rows[other] for other in ADJACENT_IMAGES if other != key)
        contrasts[f"adjacent:{key}"] = Contrast(
            target, shares[target, image], control, shares[control, image]
        )
    return contrasts


class DescribedWaveforms(NamedTuple):
    """Phrases of one feature in epochs with a detected event of that type, by recording and epoch.

    Attributes:
        rows: Rows of the phrase table.
        columns: Column shares on the channels of the feature, shape `(n, 16)`.
        start_s: Start of the described window.
        end_s: End of the described window.
    """

    rows: np.ndarray
    columns: np.ndarray
    start_s: np.ndarray
    end_s: np.ndarray


def described_waveforms(
    phrases: pd.DataFrame,
    maps: np.ndarray,
    windows: pd.DataFrame,
    feature: str,
    recordings: np.ndarray,
) -> DescribedWaveforms:
    """Select the phrases of a feature whose epoch holds an event of that type.

    Args:
        phrases: Phrase table.
        maps: Attention maps of every row of the phrase table.
        windows: Event windows from `described_windows`.
        feature: Key of `TEMPORAL_CHANNELS`.
        recordings: Recording code of every row of the phrase table.
    """
    rows = np.flatnonzero((phrases["phrase"] == f"feature:{feature}").to_numpy())
    windows = windows[windows["type"] == feature]
    located = phrases.iloc[rows][_EPOCH_KEYS].merge(windows, how="left", on=_EPOCH_KEYS)
    found = located["start_s"].notna().to_numpy()
    order = np.lexsort((located["epoch"].to_numpy()[found], recordings[rows[found]]))
    rows = rows[found][order]
    return DescribedWaveforms(
        rows,
        column_shares(maps[rows], TEMPORAL_CHANNELS[feature]),
        located["start_s"].to_numpy(dtype=np.float64)[found][order],
        located["end_s"].to_numpy(dtype=np.float64)[found][order],
    )


def random_partners(recordings: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pair every phrase with another phrase of the same recording.

    The phrases of each recording, taken in ascending order of the recording codes, are
    arranged in a random cycle and paired with their predecessor in it.

    Returns:
        Index of the partner of every phrase; -1 in recordings with a single phrase.
    """
    partners = np.full(len(recordings), -1, dtype=np.int64)
    for recording in np.unique(recordings):
        members = np.flatnonzero(recordings == recording)
        if len(members) < 2:
            continue
        cycle = rng.permutation(members)
        partners[cycle] = np.roll(cycle, 1)
    return partners


def window_contrast(described: DescribedWaveforms, partners: np.ndarray) -> Contrast:
    """Contrast the attention share inside the described window with that inside the partner's window."""
    weights = window_weights(described.start_s, described.end_s)
    paired = np.flatnonzero(partners >= 0)
    target = (described.columns * weights).sum(axis=1)[paired]
    control = (described.columns[paired] * weights[partners[paired]]).sum(axis=1)
    return Contrast(described.rows[paired], target, described.rows[paired], control)


def window_curves(
    described: DescribedWaveforms,
    partners: np.ndarray,
    recordings: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Attention in 1-s bins around the midpoint of the described window and of the partner's window.

    Grid columns are binned by the offset of their center from the window midpoint.
    Values are multiples of the uniform level (one sixteenth per column), averaged within
    recordings and then across recordings, with percentile intervals from resampling the
    recordings.

    Args:
        described: Phrases from `described_waveforms`.
        partners: Partner of every phrase from `random_partners`.
        recordings: Recording code of every phrase.
        n_resamples: Number of bootstrap resamples per bin.
        seed: Seed of the bootstrap.

    Returns:
        `bin_start_s`, the curves `described` and `control` with `described_ci95` and
        `control_ci95`, and the numbers of phrases and recordings. Bins without data hold `None`.
    """
    paired = np.flatnonzero(partners >= 0)
    relative = described.columns[paired] * GRID_COLUMNS
    midpoints = (described.start_s + described.end_s) / 2
    codes = np.unique(recordings[paired], return_inverse=True)[1]
    n_recordings = int(codes.max()) + 1 if len(codes) else 0
    n_bins = len(CURVE_EDGES_S) - 1
    rng = np.random.default_rng(seed)
    curves: dict[str, Any] = {
        "bin_start_s": CURVE_EDGES_S[:-1].tolist(),
        "n_phrases": int(len(paired)),
        "n_recordings": n_recordings,
    }
    for name, centers in (("described", midpoints[paired]), ("control", midpoints[partners[paired]])):
        bins = np.digitize(COLUMN_CENTERS_S[None, :] - centers[:, None], CURVE_EDGES_S) - 1
        inside = (bins >= 0) & (bins < n_bins)
        cells = (codes[:, None] * n_bins + bins)[inside]
        counts = np.bincount(cells, minlength=n_recordings * n_bins).reshape(n_recordings, n_bins)
        sums = np.bincount(cells, weights=relative[inside], minlength=n_recordings * n_bins)
        sums = sums.reshape(n_recordings, n_bins)
        curve, intervals = [], []
        for index in range(n_bins):
            present = counts[:, index] > 0
            if not present.any():
                curve.append(None)
                intervals.append(None)
                continue
            values = sums[present, index] / counts[present, index]
            curve.append(float(values.mean()))
            resampled = values[rng.integers(len(values), size=(n_resamples, len(values)))].mean(axis=1)
            intervals.append([float(np.percentile(resampled, 2.5)), float(np.percentile(resampled, 97.5))])
        curves[name] = curve
        curves[f"{name}_ci95"] = intervals
    return curves


def _recording_means(recordings: np.ndarray, values: np.ndarray, n_recordings: int) -> np.ndarray:
    """Mean value of each recording; NaN for recordings without values."""
    counts = np.bincount(recordings, minlength=n_recordings)
    sums = np.bincount(recordings, weights=values, minlength=n_recordings)
    return np.divide(sums, counts, out=np.full(n_recordings, np.nan), where=counts > 0)


def _compare(means: dict[str, tuple[np.ndarray, np.ndarray]], selected: np.ndarray) -> dict[str, dict]:
    comparisons = {}
    for name, (target, control) in means.items():
        paired = selected & ~np.isnan(target) & ~np.isnan(control)
        comparisons[name] = paired_comparison(target[paired], control[paired])
    return add_holm_correction(comparisons)


def compare_test_sets(contrasts: dict[str, Contrast], recordings: np.ndarray, test_sets: np.ndarray) -> dict:
    """Compare the recording-level means of every contrast within each test set and over all recordings.

    Values are averaged within recordings; recordings with values in both conditions are
    paired. Each group of recordings gets one-sided paired comparisons with a Holm
    correction across the contrasts.

    Args:
        contrasts: Phrase-level values of every comparison.
        recordings: Recording code of every row of the phrase table.
        test_sets: Test set of every row of the phrase table.

    Returns:
        `{"test_sets": {name: comparisons}, "overall": comparisons}`. The overall entries
        also hold `cliffs_delta_range` and `max_p_holm` across the test sets.
    """
    n_recordings = int(recordings.max()) + 1
    recording_test_sets = np.asarray(test_sets)[np.unique(recordings, return_index=True)[1]]
    means = {
        name: (
            _recording_means(recordings[contrast.target_rows], contrast.target, n_recordings),
            _recording_means(recordings[contrast.control_rows], contrast.control, n_recordings),
        )
        for name, contrast in contrasts.items()
    }
    per_test_set = {
        str(name): _compare(means, recording_test_sets == name) for name in pd.unique(recording_test_sets)
    }
    overall = _compare(means, np.ones(n_recordings, dtype=bool))
    for name, entry in overall.items():
        tested = [comparisons[name] for comparisons in per_test_set.values() if "p_holm" in comparisons[name]]
        if tested:
            deltas = [comparison["cliffs_delta"] for comparison in tested]
            entry["cliffs_delta_range"] = [min(deltas), max(deltas)]
            entry["max_p_holm"] = max(comparison["p_holm"] for comparison in tested)
    return {"test_sets": per_test_set, "overall": overall}


def attention_statistics(
    phrases: pd.DataFrame,
    maps: np.ndarray,
    image_mass: np.ndarray,
    events: pd.DataFrame,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Compute the channel, temporal, and cross-epoch attention comparisons and the temporal curves.

    Twenty comparisons are made, each between a target and a control attention share:

    - `feature:<key>` and `stage:<label>`: share of the target-epoch attention on the
      relevant channels while the phrase is written, against the share on the same channels
      while phrases with non-overlapping relevant channels are written;
    - `temporal:<key>` for K complexes, slow waves, and REMs: share of the attention on the
      channels of the feature that falls inside the window of the largest-amplitude event
      of that type in the epoch, against the share inside the window of another phrase of
      the same recording, drawn at random;
    - `adjacent:preceding` and `adjacent:subsequent`: share of the three-image attention
      on the referenced image, against the share on that image while the other adjacent
      epoch is referenced.

    Args:
        phrases: Phrase table with the columns `dataset`, `recording`, `epoch`, and `phrase`;
            `dataset` names the test set.
        maps: Attention on the image tokens of the target epoch, shape `(n, 128)`.
        image_mass: Attention mass on the three images, shape `(n, 3)`.
        events: Detected events of the recordings, as taken by `described_windows`.
        n_resamples: Number of bootstrap resamples of the curves.
        seed: Seed of the random pairing of each temporal comparison and of the bootstrap.

    Returns:
        `{"test_sets": ..., "overall": ...}` from `compare_test_sets`, `channel_shares` from
        `phrase_channel_shares`, and `curves` with the result of `window_curves` for each
        temporal feature.
    """
    recordings = recording_codes(phrases)
    names = phrases["phrase"].to_numpy(dtype=object)
    shares = channel_shares(maps)
    contrasts = channel_contrasts(names, shares)
    windows = described_windows(events)
    curves = {}
    for feature in TEMPORAL_CHANNELS:
        described = described_waveforms(phrases, maps, windows, feature, recordings)
        partners = random_partners(recordings[described.rows], np.random.default_rng(seed))
        contrasts[f"temporal:{feature}"] = window_contrast(described, partners)
        curves[feature] = window_curves(described, partners, recordings[described.rows], n_resamples, seed)
    contrasts.update(cross_epoch_contrasts(names, image_mass))
    results = compare_test_sets(contrasts, recordings, phrases["dataset"].to_numpy(dtype=object))
    results["channel_shares"] = phrase_channel_shares(names, shares, recordings)
    results["curves"] = curves
    return results


def comparison_labels() -> dict[str, tuple[str, str]]:
    """Return the display name and the relevant region of each of the twenty comparisons."""
    labels = {}
    for key, feature in FEATURES.items():
        labels[f"feature:{key}"] = (feature.name, ", ".join(feature.channels))
    for stage, channels in STAGE_CHANNELS.items():
        labels[f"stage:{stage}"] = (f"Stage {stage}", ", ".join(channels))
    for key, channels in TEMPORAL_CHANNELS.items():
        labels[f"temporal:{key}"] = (FEATURES[key].name, f"{', '.join(channels)} (waveform window)")
    for key in ADJACENT_IMAGES:
        labels[f"adjacent:{key}"] = (f"{key.capitalize()} epoch", f"{key.capitalize()} image")
    return labels


def table_rows(results: dict) -> list[dict]:
    """Return one table row per comparison from the result of `attention_statistics`.

    Target and control shares are in percent, per test set and over all recordings
    (`overall`). `cliffs_delta` is the overall effect size with its range across test sets,
    and `max_p_holm` the largest Holm-corrected p-value among the test sets. Cells of
    comparisons with too few paired recordings are `None`.
    """
    groups = {**results["test_sets"], "overall": results["overall"]}
    rows = []
    for name, (phrase, region) in comparison_labels().items():
        row: dict[str, Any] = {"comparison": name, "phrase": phrase, "region": region}
        for group, comparisons in groups.items():
            for condition in ("target", "control"):
                value = comparisons[name].get(condition)
                row[f"{group}_{condition}"] = None if value is None else 100 * value
        overall = results["overall"][name]
        low, high = overall.get("cliffs_delta_range", (None, None))
        row.update(
            cliffs_delta=overall.get("cliffs_delta"),
            cliffs_delta_min=low,
            cliffs_delta_max=high,
            max_p_holm=overall.get("max_p_holm"),
        )
        rows.append(row)
    return rows


def _format_cell(column: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if column == "max_p_holm":
        return f"{value:.3g}"
    return f"{value:.2f}" if column.startswith("cliffs_delta") else f"{value:.1f}"


def write_table(path: str | Path, rows: list[dict]) -> None:
    """Write table rows to a CSV file with shares rounded to one decimal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(rows[0])
        for row in rows:
            writer.writerow([_format_cell(column, value) for column, value in row.items()])


def _print_table(rows: list[dict]) -> None:
    widths = (22, 20, 28, 18, 26, 0)
    header = ("Comparison", "Phrase", "Region", "Target/control (%)", "Cliff's delta (range)", "Max p")
    print("".join(f"{name:<{width}}" for name, width in zip(header, widths)))
    for row in rows:
        cell = {column: _format_cell(column, value) for column, value in row.items()}
        shares = f"{cell['overall_target']} / {cell['overall_control']}" if cell["overall_target"] else ""
        delta = cell["cliffs_delta"]
        if cell["cliffs_delta_min"]:
            delta += f" ({cell['cliffs_delta_min']} to {cell['cliffs_delta_max']})"
        values = (cell["comparison"], cell["phrase"], cell["region"], shares, delta, cell["max_p_holm"])
        print("".join(f"{value:<{width}}" for value, width in zip(values, widths)))


def _run(args: argparse.Namespace) -> None:
    if args.step == "events":
        if not args.datasets:
            raise SystemExit("The events step requires --datasets.")
        for dataset in args.datasets:
            paths = detect_events(
                Path(args.data_root) / dataset,
                detector_python=args.kc_detector_python,
                detector_repo=args.kc_detector_repo,
                num_processes=args.num_processes,
            )
            print(f"Wrote {len(paths)} event tables to {paths[0].parent}")
        return

    if not args.attention_dir:
        raise SystemExit(f"The {args.step} step requires --attention_dir.")
    if args.step == "extract":
        if not args.predictions or not args.model_path:
            raise SystemExit("The extract step requires --predictions and --model_path.")
        records = [record for path in args.predictions for record in read_jsonl(path)]
        records = records[: args.limit] if args.limit else records
        n_epochs = extract_attention(
            records, args.model_path, args.attention_dir, prompt=args.prompt, device=args.device
        )
        print(f"Extracted the attention of {n_epochs} epochs into {args.attention_dir}")
        return

    phrases, maps, image_mass = load_attention(args.attention_dir)
    recordings = phrases[["dataset", "recording"]].drop_duplicates().itertuples(index=False, name=None)
    events = load_events(args.data_root, recordings)
    results = attention_statistics(
        phrases, maps, image_mass, events, n_resamples=args.n_resamples, seed=args.seed
    )
    rows = table_rows(results)
    print(f"Comparisons over {len(results['test_sets'])} test set(s): {', '.join(results['test_sets'])}")
    _print_table(rows)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.table:
        write_table(args.table, rows)


def register(subparsers, config: dict) -> None:
    """Add the `attention` sub-command."""
    parser = subparsers.add_parser(
        "attention", help="attention from located phrases to channels, waveform windows, and adjacent epochs"
    )
    parser.add_argument("step", choices=["events", "extract", "stats"],
                        help="events: detect slow waves, REMs, and K complexes in the stored signals; "
                             "extract: read the attention of the located phrases from the model; "
                             "stats: compute the comparisons from the extracted attention")
    parser.add_argument("--attention_dir",
                        help="directory with the attention files of each recording (extract, stats)")
    parser.add_argument("--datasets", nargs="+", default=config.get("datasets"),
                        help="datasets under --data_root whose stored signals are searched (events)")
    parser.add_argument("--kc_detector_python", default=config.get("kc_detector_python"),
                        help="Python interpreter of the K-complex detector environment (events)")
    parser.add_argument("--kc_detector_repo", default=config.get("kc_detector_repo"),
                        help="local clone of the K-complex detector repository (events)")
    parser.add_argument("--num_processes", type=int, default=config.get("num_processes", 8),
                        help="parallel worker processes (events)")
    parser.add_argument("--predictions", nargs="+", help="prediction files from scripts/infer.py (extract)")
    parser.add_argument("--model_path", default=config.get("model_path"),
                        help="model that produced the predictions (extract)")
    parser.add_argument("--prompt", default=config.get("prompt", "sft_fine"),
                        help="name of the staging prompt in sleepvlm/prompts (extract)")
    parser.add_argument("--device", default=config.get("device", "cuda:0"),
                        help="device that holds the model (extract)")
    parser.add_argument("--limit", type=int, help="read at most this many prediction records (extract)")
    parser.add_argument("--data_root", default=config.get("data_root", "data"),
                        help="root of the preprocessed datasets with the stored signals and event tables "
                             "(events, stats)")
    parser.add_argument("--n_resamples", type=int, default=config.get("n_resamples", N_RESAMPLES),
                        help="bootstrap resamples of the temporal curves")
    parser.add_argument("--seed", type=int, default=config.get("seed", SEED),
                        help="seed of the random pairing and the bootstrap")
    parser.add_argument("--output", help="JSON file for the statistics")
    parser.add_argument("--table", help="CSV file for the table of comparisons")
    parser.set_defaults(run=_run)
