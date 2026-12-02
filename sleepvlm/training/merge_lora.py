"""Merging of LoRA adapters into their base model."""

from __future__ import annotations

import json
import re
from pathlib import Path

from peft import PeftModel

from sleepvlm.inference.hf_infer import load_model, load_processor

_CHECKPOINT_NAME = re.compile(r"^checkpoint-(\d+)$")


def list_checkpoints(run_dir: str | Path) -> list[Path]:
    """Return the `checkpoint-<step>` directories of a training run, ordered by step."""
    checkpoints = [
        path for path in Path(run_dir).iterdir() if path.is_dir() and _CHECKPOINT_NAME.match(path.name)
    ]
    return sorted(checkpoints, key=lambda path: int(path.name.split("-")[1]))


def ensure_tied_embeddings(model_dir: str | Path) -> None:
    """Record `tie_word_embeddings` at the top level of a saved `config.json`.

    The flag is copied from `text_config` when the top-level entry is missing.
    """
    path = Path(model_dir) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    tied = config.get("text_config", {}).get("tie_word_embeddings")
    if tied is not None and "tie_word_embeddings" not in config:
        config["tie_word_embeddings"] = tied
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def merge_lora(adapter_dir: str | Path, base_model: str | Path, output_dir: str | Path) -> Path:
    """Merge a LoRA adapter into `base_model` on the CPU and save the full model with its processor."""
    model = PeftModel.from_pretrained(load_model(base_model), str(adapter_dir))
    model = model.merge_and_unload()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    load_processor(base_model).save_pretrained(output_dir)
    ensure_tied_embeddings(output_dir)
    return output_dir
