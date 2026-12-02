"""Inference with the Hugging Face Transformers backend."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from sleepvlm import MODEL_FAMILIES, detect_model_family
from sleepvlm.inference.parser import staging_record
from sleepvlm.prompts import staging_messages


def load_processor(model_path: str | Path, family: str | None = None):
    """Load the processor with the image bounds of the model family."""
    bounds = MODEL_FAMILIES[family or detect_model_family(model_path)]
    return AutoProcessor.from_pretrained(
        str(model_path), min_pixels=bounds["min_pixels"], max_pixels=bounds["max_pixels"]
    )


def _patch_embedding_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Embed image patches, adding the bias after the bias-free convolution."""
    projection = self.proj
    hidden_states = hidden_states.view(
        -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
    )
    hidden_states = F.conv3d(
        hidden_states.to(projection.weight.dtype), projection.weight, None, stride=projection.stride
    )
    return hidden_states.view(-1, self.embed_dim) + projection.bias


def load_model(model_path: str | Path, dtype: torch.dtype = torch.bfloat16, **kwargs):
    """Load a vision-language model.

    `tie_word_embeddings` of the text config is copied to the top-level config. A
    patch-embedding convolution with a bias is evaluated as a bias-free convolution
    followed by the addition of the bias.
    """
    config = AutoConfig.from_pretrained(str(model_path))
    text_config = getattr(config, "text_config", None)
    if text_config is not None and getattr(text_config, "tie_word_embeddings", False):
        config.tie_word_embeddings = True
    model = AutoModelForImageTextToText.from_pretrained(str(model_path), config=config, dtype=dtype, **kwargs)
    patch_embed = getattr(getattr(model.model, "visual", None), "patch_embed", None)
    if patch_embed is not None and patch_embed.proj.bias is not None:
        patch_embed.forward = types.MethodType(_patch_embedding_forward, patch_embed)
    return model


def load_images(messages: list[dict], family: str) -> list[Any]:
    """Load the images referenced in `messages` as PIL images."""
    images, _ = process_vision_info(messages, image_patch_size=MODEL_FAMILIES[family]["patch_size"])
    return images or []


def render_prompt(processor, messages: list[dict], family: str) -> str:
    """Render `messages` with the chat template, ending at the start of the assistant turn."""
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **MODEL_FAMILIES[family]["chat_template_kwargs"],
    )


class HFGenerator:
    """Greedy text generation for chat messages that reference local images."""

    def __init__(self, model_path: str | Path, device_map: str | dict = "auto"):
        self.family = detect_model_family(model_path)
        self.processor = load_processor(model_path, self.family)
        self.processor.tokenizer.padding_side = "left"
        self.model = load_model(model_path, device_map=device_map).eval()

    @torch.inference_mode()
    def generate(self, conversations: list[list[dict]], max_new_tokens: int = 1024) -> list[str]:
        """Return one generated text per conversation."""
        texts = [render_prompt(self.processor, messages, self.family) for messages in conversations]
        images = [load_images(messages, self.family) for messages in conversations]
        inputs = self.processor(
            text=texts,
            images=images if any(images) else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)

    def stage_windows(
        self,
        windows: list[dict],
        system_prompt: str,
        batch_size: int = 8,
        max_new_tokens: int = 1024,
    ) -> list[dict]:
        """Stage every window and return one inference record per window."""
        records = []
        for start in tqdm(range(0, len(windows), batch_size), desc="Inference"):
            batch = windows[start : start + batch_size]
            conversations = [staging_messages(system_prompt, window["images"]) for window in batch]
            outputs = self.generate(conversations, max_new_tokens=max_new_tokens)
            records.extend(staging_record(window, output) for window, output in zip(batch, outputs))
        return records
