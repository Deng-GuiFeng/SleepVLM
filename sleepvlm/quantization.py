"""Post-training weight quantization with Intel AutoRound."""

from __future__ import annotations

import json
import logging
import random
import shutil
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import yaml

from sleepvlm import STAGES, detect_model_family
from sleepvlm.inference.parser import parse_staging_output

if TYPE_CHECKING:
    from torch import nn

logger = logging.getLogger(__name__)

# Linear layers whose name contains one of these parts keep 16-bit floating-point weights.
KEPT_IN_16BIT = ("visual", "vision", "lm_head", ".linear_attn.")

# Number of quantized linear layers of Qwen2.5-VL-3B and Qwen3.5-0.8B.
EXPECTED_QUANTIZED_LAYERS = {"qwen2_5_vl": 252, "qwen3_5": 96}

CALIBRATION_BATCH_SIZE = 1
DEVICE_INDEX = 0


@dataclass
class QuantizationConfig:
    """Quantization settings; see `configs/quantization.yaml`."""

    model_path: str
    train_file: str
    output_dir: str
    image_root: str | None = None
    scheme: str = "W4A16"
    bits: int = 4
    group_size: int = 128
    iters: int = 200
    num_samples: int = 5000
    seqlen: int = 3140
    export_format: str = "auto_round"
    dataloader_num_workers: int = 4
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "QuantizationConfig":
        """Load a YAML config and apply the non-`None` entries of `overrides`."""
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        values.update({key: value for key, value in (overrides or {}).items() if value is not None})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown quantization options: {sorted(unknown)}")
        return cls(**values)


def is_kept_in_16bit(name: str) -> bool:
    """Return whether the linear layer `name` keeps 16-bit floating-point weights.

    This holds for the vision encoder, the output head, and the token-mixing modules of
    linear-attention blocks.
    """
    return any(part in name for part in KEPT_IN_16BIT)


def _linear_layer_names(model: nn.Module) -> list[str]:
    from torch import nn

    return [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]


def select_quantized_layers(model: nn.Module) -> list[str]:
    """Return the full names of the linear layers that are quantized."""
    return [name for name in _linear_layer_names(model) if not is_kept_in_16bit(name)]


def build_layer_config(model: nn.Module, family: str) -> dict[str, dict[str, int]]:
    """Return the AutoRound layer settings that keep the unquantized linear layers in 16 bits.

    Raises:
        RuntimeError: If the number of quantized linear layers differs from
            `EXPECTED_QUANTIZED_LAYERS[family]`.
    """
    quantized = select_quantized_layers(model)
    expected = EXPECTED_QUANTIZED_LAYERS[family]
    if len(quantized) != expected:
        raise RuntimeError(
            f"Expected {expected} quantized linear layers for model family {family!r}, "
            f"found {len(quantized)}."
        )
    return {name: {"bits": 16} for name in _linear_layer_names(model) if is_kept_in_16bit(name)}


def target_stage(messages: list[dict]) -> str:
    """Return the sleep stage stated in the target turn of a training sample."""
    target = messages[-1]
    stage = parse_staging_output(target["content"]).stage if target["role"] == "assistant" else None
    if stage is None:
        raise ValueError("A calibration sample must end with a target turn that states the sleep stage.")
    return stage


def stratified_sample(stages: Sequence[str], num_samples: int, seed: int = 42) -> list[int]:
    """Draw sample indices in proportion to the stage distribution.

    Each stage contributes `num_samples` times its share of the samples, rounded down,
    and at least one sample. Remaining places are filled at random from the samples
    not yet drawn.

    Args:
        stages: Sleep stage of every available sample.
        num_samples: Number of samples to draw.
        seed: Seed of the random number generator.

    Returns:
        At most `num_samples` distinct indices into `stages`.
    """
    buckets: dict[str, list[int]] = {}
    for index, stage in enumerate(stages):
        buckets.setdefault(stage, []).append(index)

    rng = random.Random(seed)
    selected: list[int] = []
    for bucket in buckets.values():
        quota = min(len(bucket), max(1, int(num_samples * len(bucket) / len(stages))))
        selected.extend(rng.sample(bucket, quota))

    shortfall = num_samples - len(selected)
    if shortfall > 0:
        drawn = set(selected)
        remaining = [index for bucket in buckets.values() for index in bucket if index not in drawn]
        selected.extend(rng.sample(remaining, min(shortfall, len(remaining))))
    return selected[:num_samples]


def prompt_messages(messages: list[dict]) -> list[dict]:
    """Return the system and user turns of a training sample, without its target turn."""
    return [message for message in messages if message["role"] != "assistant"]


class CalibrationDataset:
    """Model inputs of single staging prompts.

    Each item holds the tokenized system and user turns of one training sample, ending
    at the start of the assistant turn, together with its epoch images.

    Args:
        samples: Chat conversations of the training samples.
        processor: Processor of the model.
        family: Model family of the processor.
    """

    def __init__(self, samples: Sequence[list[dict]], processor, family: str):
        self.samples = samples
        self.processor = processor
        self.family = family

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        from sleepvlm.inference.hf_infer import load_images, render_prompt

        prompt = prompt_messages(self.samples[index])
        inputs = self.processor(
            text=[render_prompt(self.processor, prompt, self.family)],
            images=[load_images(prompt, self.family)],
            return_tensors="pt",
        )
        return dict(inputs)


def _unbatch(batch: list[dict]) -> dict:
    return batch[0]


def flatten_export(output_dir: str | Path) -> None:
    """Move a model that was exported into a sub-directory of `output_dir` up into `output_dir`."""
    output_dir = Path(output_dir)
    if (output_dir / "config.json").is_file():
        return
    nested = [path for path in output_dir.iterdir() if (path / "config.json").is_file()]
    if len(nested) != 1:
        raise FileNotFoundError(f"Expected one exported model under {output_dir}, found {len(nested)}.")
    for item in nested[0].iterdir():
        shutil.move(str(item), str(output_dir / item.name))
    nested[0].rmdir()


def compact_weight_shards(model_dir: str | Path) -> None:
    """Rewrite the weight shards so that every indexed tensor is stored exactly once."""
    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors.torch import load_file, save_file

    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    state = {}
    for filename in sorted(set(weight_map.values())):
        tensors = load_file(model_dir / filename)
        state.update({name: tensor for name, tensor in tensors.items() if weight_map.get(name) == filename})
    for path in model_dir.glob("model*.safetensors"):
        path.unlink()
    index_path.unlink()

    split = split_torch_state_dict_into_shards(state, filename_pattern="model{suffix}.safetensors")
    for filename, names in split.filename_to_tensors.items():
        save_file({name: state[name] for name in names}, model_dir / filename, metadata={"format": "pt"})
    if split.is_sharded:
        index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
        index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def quantize(config: QuantizationConfig) -> Path:
    """Quantize a merged checkpoint and return the directory of the quantized model.

    The linear layers of the language model are quantized, except the token-mixing
    modules of linear-attention blocks. Calibration inputs are the staging prompts and epoch images
    of samples drawn from the training file in proportion to its stage distribution.
    The quantized model is saved together with its processor.

    Raises:
        FileExistsError: If `config.output_dir` exists and is not empty.
    """
    from auto_round import AutoRound
    from torch.utils.data import DataLoader, Subset

    from sleepvlm.inference.hf_infer import load_model, load_processor
    from sleepvlm.training.collator import ChatDataset
    from sleepvlm.training.merge_lora import ensure_tied_embeddings

    output_dir = Path(config.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory {output_dir} is not empty.")

    dataset = ChatDataset(config.train_file, config.image_root)
    stages = [target_stage(record["messages"]) for record in dataset.records]
    indices = stratified_sample(stages, config.num_samples, config.seed)
    if not indices:
        raise ValueError(f"No calibration samples found in {config.train_file}.")
    counts = Counter(stages[index] for index in indices)
    logger.info(
        "calibration samples: %d of %d | %s",
        len(indices), len(stages), ", ".join(f"{stage}: {counts[stage]}" for stage in STAGES),
    )

    family = detect_model_family(config.model_path)
    processor = load_processor(config.model_path, family)
    model = load_model(config.model_path, device_map=f"cuda:{DEVICE_INDEX}").eval()
    layer_config = build_layer_config(model, family)
    logger.info(
        "quantized linear layers: %d | kept in 16-bit: %d",
        EXPECTED_QUANTIZED_LAYERS[family], len(layer_config),
    )

    num_workers = config.dataloader_num_workers
    loader = DataLoader(
        CalibrationDataset(Subset(dataset, indices), processor, family),
        batch_size=CALIBRATION_BATCH_SIZE,
        shuffle=False,
        collate_fn=_unbatch,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    autoround = AutoRound(
        model,
        tokenizer=processor.tokenizer,
        processor=processor,
        scheme=config.scheme,
        bits=config.bits,
        group_size=config.group_size,
        layer_config=layer_config,
        dataset=loader,
        nsamples=len(indices),
        seqlen=config.seqlen,
        iters=config.iters,
        batch_size=CALIBRATION_BATCH_SIZE,
        seed=config.seed,
        device_map=DEVICE_INDEX,
        quant_nontext_module=False,
        low_gpu_mem_usage=False,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format=config.export_format)

    flatten_export(output_dir)
    compact_weight_shards(output_dir)
    processor.save_pretrained(output_dir)
    ensure_tied_embeddings(output_dir)
    logger.info("saved %s", output_dir)
    return output_dir
