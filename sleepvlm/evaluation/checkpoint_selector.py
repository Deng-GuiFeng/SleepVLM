"""Selection of the fine-tuning checkpoint with the highest validation kappa."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

from sleepvlm.evaluation.metrics import classification_metrics, recording_matrices
from sleepvlm.training.merge_lora import list_checkpoints, merge_lora


def pooled_kappa(records: list[dict]) -> float:
    """Cohen's kappa over the pooled epochs of the given inference records."""
    matrices = recording_matrices(records)
    if not matrices:
        raise ValueError("The validation records hold no annotated epochs.")
    return classification_metrics(np.sum(list(matrices.values()), axis=0))["kappa"]


def select_checkpoint(
    run_dir: str | Path,
    base_model: str | Path,
    stage_validation_set: Callable[[Path], list[dict]],
) -> dict:
    """Evaluate every checkpoint of a training run and keep the best merged model.

    Each `checkpoint-<step>` adapter is merged into `base_model` and staged on the
    validation set. The merged model with the highest pooled kappa is kept as
    `<run_dir>/selected`, and the scores are written to `<run_dir>/selection.json`.

    Args:
        run_dir: Training output directory.
        base_model: Model the adapters were trained on.
        stage_validation_set: Maps a merged model directory to the inference
            records of the validation epochs.

    Returns:
        `{"kappa": {step: value}, "selected": step}`.
    """
    run_dir = Path(run_dir)
    selected_dir = run_dir / "selected"
    scores: dict[int, float] = {}
    best_step = None
    for checkpoint in list_checkpoints(run_dir):
        step = int(checkpoint.name.split("-")[1])
        merged = merge_lora(checkpoint, base_model, run_dir / f"merged-{step}")
        scores[step] = pooled_kappa(stage_validation_set(merged))
        print(f"checkpoint-{step}: validation kappa {scores[step]:.4f}")
        if best_step is None or scores[step] > scores[best_step]:
            best_step = step
            shutil.rmtree(selected_dir, ignore_errors=True)
            merged.rename(selected_dir)
        else:
            shutil.rmtree(merged)
    if best_step is None:
        raise FileNotFoundError(f"No checkpoint-<step> directory found in {run_dir}.")
    result = {"kappa": scores, "selected": best_step}
    (run_dir / "selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
