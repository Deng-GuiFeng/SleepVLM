"""SleepVLM: rule-grounded sleep staging with a vision-language model."""

import json
from pathlib import Path

__version__ = "1.0.0"

STAGES = ("W", "N1", "N2", "N3", "R")
STAGE_TO_INDEX = {stage: index for index, stage in enumerate(STAGES)}
UNKNOWN_STAGE = "U"

# Image-processor bounds and chat-template options of the supported base models.
# A 448 x 224 waveform image maps to `image_tokens` visual tokens under these bounds.
MODEL_FAMILIES = {
    "qwen2_5_vl": {
        "min_pixels": 3136,
        "max_pixels": 12845056,
        "patch_size": 14,
        "image_tokens": 128,
        "chat_template_kwargs": {},
    },
    "qwen3_5": {
        "min_pixels": 4096,
        "max_pixels": 1310720,
        "patch_size": 16,
        "image_tokens": 98,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}


def detect_model_family(model_path: str | Path) -> str:
    """Return the model family recorded in `config.json` (local directory or Hugging Face Hub ID)."""
    config_file = Path(model_path) / "config.json"
    if config_file.is_file():
        family = json.loads(config_file.read_text(encoding="utf-8")).get("model_type")
    else:
        from transformers import AutoConfig

        family = getattr(AutoConfig.from_pretrained(str(model_path)), "model_type", None)
    if family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model_type {family!r} in {model_path}; "
            f"expected one of {sorted(MODEL_FAMILIES)}."
        )
    return family
