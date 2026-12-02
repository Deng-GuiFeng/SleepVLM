"""Batch construction for chat-format training samples."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from sleepvlm import MODEL_FAMILIES
from sleepvlm.data.dataset import read_jsonl
from sleepvlm.inference.hf_infer import load_images, render_prompt

IGNORE_INDEX = -100
END_OF_TURN = "<|im_end|>"


class ChatDataset(Dataset):
    """JSON Lines dataset whose records hold a `messages` list ending with the target turn."""

    def __init__(self, path: str | Path, image_root: str | Path | None = None):
        self.records = read_jsonl(path)
        self.image_root = Path(image_root) if image_root else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> list[dict]:
        messages = self.records[index]["messages"]
        if self.image_root is None:
            return messages
        resolved = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {**part, "image": str(self.image_root / part["image"])} if part.get("type") == "image" else part
                    for part in content
                ]
            resolved.append({**message, "content": content})
        return resolved


class ChatCollator:
    """Tokenize conversations and supervise the final assistant turn.

    The loss covers the target text and the end-of-turn token; every other position
    is labeled `IGNORE_INDEX`.
    """

    def __init__(self, processor, family: str):
        self.processor = processor
        self.family = family
        self.tokenizer = processor.tokenizer
        self.end_of_turn_id = self.tokenizer.convert_tokens_to_ids(END_OF_TURN)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(processor.image_token)

    def __call__(self, batch: list[list[dict]]) -> dict[str, torch.Tensor]:
        texts, images, targets = [], [], []
        for messages in batch:
            *prompt, answer = messages
            if answer["role"] != "assistant":
                raise ValueError("The last message of a training sample must be the assistant target.")
            texts.append(render_prompt(self.processor, prompt, self.family) + answer["content"] + END_OF_TURN + "\n")
            images.append(load_images(prompt, self.family))
            targets.append(self.tokenizer(answer["content"], add_special_tokens=False).input_ids)

        has_images = any(images)
        inputs = self.processor(
            text=texts,
            images=images if has_images else None,
            padding=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"]
        if has_images:
            expected = sum(len(sample) for sample in images) * MODEL_FAMILIES[self.family]["image_tokens"]
            found = int((input_ids == self.image_token_id).sum())
            if found != expected:
                raise ValueError(
                    f"Expected {expected} visual tokens in the batch, found {found}; "
                    "waveform images must be 448 x 224 and must not be rescaled."
                )

        labels = torch.full_like(input_ids, IGNORE_INDEX)
        for row, target in enumerate(targets):
            end = int((input_ids[row] == self.end_of_turn_id).nonzero()[-1])
            start = end - len(target)
            if input_ids[row, start:end].tolist() != target:
                raise ValueError("Target tokens do not align with the tokenized conversation.")
            labels[row, start : end + 1] = input_ids[row, start : end + 1]
        inputs["labels"] = labels
        return dict(inputs)
