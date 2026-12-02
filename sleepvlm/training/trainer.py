"""LoRA training for waveform-perceptual pre-training and supervised fine-tuning."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from transformers import get_scheduler

from sleepvlm import detect_model_family
from sleepvlm.inference.hf_infer import load_model, load_processor
from sleepvlm.training.collator import IGNORE_INDEX, ChatCollator, ChatDataset

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training settings; see `configs/wpt.yaml`, `configs/sft.yaml`, and `configs/rft.yaml`."""

    model_path: str
    train_file: str
    output_dir: str
    model_family: str = "qwen2_5_vl"
    image_root: str | None = None
    freeze_vision_encoder: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    num_train_epochs: int = 15
    per_device_train_batch_size: int = 6
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "linear"
    bf16: bool = True
    save_steps: int = 1000
    max_steps: int | None = None
    logging_steps: int = 10
    dataloader_num_workers: int = 4
    loss_chunk_size: int = 1024
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "TrainingConfig":
        """Load a YAML config and apply the non-`None` entries of `overrides`."""
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        values.update({key: value for key, value in (overrides or {}).items() if value is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown training options: {sorted(unknown)}")
        if "adam_betas" in values:
            values["adam_betas"] = tuple(values["adam_betas"])
        return cls(**values)


def is_vision_module(name: str) -> bool:
    """Return whether a module name lies inside the vision encoder."""
    return any(part in ("visual", "vision") for part in name.split("."))


def select_lora_targets(model: nn.Module, freeze_vision_encoder: bool) -> list[str]:
    """Return the full names of the linear layers that receive LoRA adapters.

    All linear layers of the language model are selected, together with those of the
    vision encoder unless it is frozen. The output head is never adapted.
    """
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name == "lm_head" or name.endswith(".lm_head"):
            continue
        if freeze_vision_encoder and is_vision_module(name):
            continue
        targets.append(name)
    return targets


def _chunk_nll(lm_head: nn.Module, states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(lm_head(states).float(), targets, reduction="sum")


def supervised_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Mean next-token cross-entropy over the supervised positions.

    Vocabulary logits are computed for supervised positions only, in chunks whose
    activations are recomputed during the backward pass.
    """
    shifted = labels[:, 1:]
    mask = shifted != IGNORE_INDEX
    states = hidden_states[:, :-1][mask]
    targets = shifted[mask]
    total = hidden_states.new_zeros((), dtype=torch.float32)
    for chunk_states, chunk_targets in zip(states.split(chunk_size), targets.split(chunk_size)):
        if chunk_states.requires_grad:
            total = total + checkpoint(_chunk_nll, lm_head, chunk_states, chunk_targets, use_reentrant=False)
        else:
            total = total + _chunk_nll(lm_head, chunk_states, chunk_targets)
    return total / max(targets.numel(), 1)


class LossModel(nn.Module):
    """Wrap a vision-language model so that its forward pass returns the training loss."""

    def __init__(self, model: nn.Module, chunk_size: int):
        super().__init__()
        self.model = model
        self.chunk_size = chunk_size

    def forward(self, labels: torch.Tensor, **inputs) -> torch.Tensor:
        backbone = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        hidden_states = backbone.model(**inputs)[0]
        return supervised_lm_loss(hidden_states, backbone.lm_head, labels, self.chunk_size)


def attach_lora(model: nn.Module, config: TrainingConfig) -> nn.Module:
    """Attach LoRA adapters to the selected linear layers and freeze all other parameters."""
    targets = select_lora_targets(model, config.freeze_vision_encoder)
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    vision_trainable = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and is_vision_module(name)
    )
    if config.freeze_vision_encoder and vision_trainable:
        raise RuntimeError("The vision encoder holds trainable parameters although it is frozen.")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "LoRA on %d linear layers | trainable parameters: %d (vision encoder: %d)",
        len(targets), trainable, vision_trainable,
    )
    return model


def build_lora_model(config: TrainingConfig) -> nn.Module:
    """Load the base model and attach LoRA adapters."""
    model = load_model(config.model_path)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return attach_lora(model, config)


def train(config: TrainingConfig) -> Path:
    """Run LoRA training and return the path of the final checkpoint."""
    accelerator = Accelerator(
        mixed_precision="bf16" if config.bf16 else "no",
        gradient_accumulation_steps=config.gradient_accumulation_steps,
    )
    logging.basicConfig(
        level=logging.INFO if accelerator.is_main_process else logging.WARNING,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    set_seed(config.seed)
    family = detect_model_family(config.model_path)
    if family != config.model_family:
        raise ValueError(
            f"model_family is {config.model_family!r}, but {config.model_path} is a {family!r} model."
        )
    output_dir = Path(config.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)

    processor = load_processor(config.model_path, config.model_family)
    model = LossModel(build_lora_model(config), config.loss_chunk_size)
    dataset = ChatDataset(config.train_file, config.image_root)
    loader = DataLoader(
        dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        num_workers=config.dataloader_num_workers,
        collate_fn=ChatCollator(processor, config.model_family),
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        betas=config.adam_betas,
        eps=config.adam_epsilon,
        weight_decay=config.weight_decay,
    )
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    steps_per_epoch = math.ceil(len(loader) / config.gradient_accumulation_steps)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps:
        total_steps = min(total_steps, config.max_steps)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = accelerator.prepare(
        get_scheduler(
            config.lr_scheduler_type,
            optimizer,
            num_warmup_steps=warmup_steps * accelerator.num_processes,
            num_training_steps=total_steps * accelerator.num_processes,
        )
    )
    logger.info(
        "samples: %d | processes: %d | effective batch size: %d | steps: %d (warmup %d)",
        len(dataset),
        accelerator.num_processes,
        config.per_device_train_batch_size * accelerator.num_processes * config.gradient_accumulation_steps,
        total_steps,
        warmup_steps,
    )

    def save_checkpoint(step: int) -> Path:
        path = output_dir / f"checkpoint-{step}"
        accelerator.unwrap_model(model).model.save_pretrained(path)
        logger.info("saved %s", path)
        return path

    step = 0
    last_saved = None
    window_start = time.perf_counter()
    model.train()
    for epoch in range(config.num_train_epochs):
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        for batch in loader:
            with accelerator.accumulate(model):
                loss = model(**batch)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if not accelerator.sync_gradients:
                continue
            step += 1
            if accelerator.is_main_process and step % config.logging_steps == 0:
                elapsed = time.perf_counter() - window_start
                window_start = time.perf_counter()
                memory = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                logger.info(
                    "step %d/%d | epoch %d | loss %.4f | lr %.3e | %.2f s/step | peak memory %.1f GiB",
                    step, total_steps, epoch + 1, loss.item(), scheduler.get_last_lr()[0],
                    elapsed / config.logging_steps, memory,
                )
            if accelerator.is_main_process and step % config.save_steps == 0:
                last_saved = save_checkpoint(step)
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process and (last_saved is None or last_saved.name != f"checkpoint-{step}"):
        last_saved = save_checkpoint(step)
    accelerator.end_training()
    return output_dir / f"checkpoint-{step}"
