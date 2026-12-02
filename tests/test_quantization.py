"""Tests for calibration sampling and layer selection in `sleepvlm.quantization`."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest
import yaml

from sleepvlm import MODEL_FAMILIES
from sleepvlm.data.dataset import staging_target
from sleepvlm.prompts import staging_messages
from sleepvlm.quantization import (
    EXPECTED_QUANTIZED_LAYERS,
    CalibrationDataset,
    QuantizationConfig,
    build_layer_config,
    flatten_export,
    is_kept_in_16bit,
    prompt_messages,
    select_quantized_layers,
    stratified_sample,
    target_stage,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "quantization.yaml"

FULL_ATTENTION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
LINEAR_ATTENTION = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
)
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def language_model_layers(num_blocks: int, full_attention_every: int) -> list[str]:
    """Linear-layer names of a decoder in which every n-th block uses full attention."""
    names = []
    for block in range(num_blocks):
        full = (block + 1) % full_attention_every == 0
        for layer in (FULL_ATTENTION if full else LINEAR_ATTENTION) + MLP:
            names.append(f"model.language_model.layers.{block}.{layer}")
    return names


def repeated(counts: dict[str, int]) -> list[str]:
    return [stage for stage, count in counts.items() for _ in range(count)]


def test_yaml_defaults():
    values = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert values["scheme"] == "W4A16"
    assert values["bits"] == 4
    assert values["group_size"] == 128
    assert values["iters"] == 200
    assert values["num_samples"] == 5000
    assert values["seqlen"] == 3140
    assert values["export_format"] == "auto_round"
    assert values["seed"] == 42


def test_config_defaults_equal_yaml():
    from_yaml = QuantizationConfig.from_yaml(CONFIG_PATH)
    defaults = QuantizationConfig(
        model_path=from_yaml.model_path,
        train_file=from_yaml.train_file,
        output_dir=from_yaml.output_dir,
        image_root=from_yaml.image_root,
    )
    assert from_yaml == defaults


def test_config_overrides(tmp_path):
    config = QuantizationConfig.from_yaml(CONFIG_PATH, {"num_samples": 16, "iters": 2, "seqlen": None})
    assert (config.num_samples, config.iters, config.seqlen) == (16, 2, 3140)

    path = tmp_path / "config.yaml"
    path.write_text("model_path: a\ntrain_file: b\noutput_dir: c\nrounds: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rounds"):
        QuantizationConfig.from_yaml(path)


@pytest.mark.parametrize(
    "name",
    [
        "model.visual.blocks.0.attn.qkv",
        "model.visual.merger.mlp.0",
        "vision_tower.blocks.3.mlp.fc1",
        "lm_head",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.22.linear_attn.out_proj",
    ],
)
def test_layers_kept_in_16bit(name):
    assert is_kept_in_16bit(name)


@pytest.mark.parametrize(
    "name",
    [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.o_proj",
        "model.language_model.layers.35.mlp.gate_proj",
        "model.language_model.layers.7.mlp.down_proj",
    ],
)
def test_layers_quantized(name):
    assert not is_kept_in_16bit(name)


def test_expected_counts_cover_all_model_families():
    assert EXPECTED_QUANTIZED_LAYERS == {"qwen2_5_vl": 252, "qwen3_5": 96}
    assert set(EXPECTED_QUANTIZED_LAYERS) == set(MODEL_FAMILIES)


def test_name_rule_on_full_attention_decoder():
    # 36 blocks, each with 4 attention projections and 3 MLP projections.
    names = language_model_layers(num_blocks=36, full_attention_every=1)
    assert sum(not is_kept_in_16bit(name) for name in names) == 36 * 7 == 252


def test_name_rule_on_hybrid_decoder():
    # 24 blocks: 6 with full attention (4 projections), 18 with linear attention
    # (5 projections), and 3 MLP projections in every block.
    names = language_model_layers(num_blocks=24, full_attention_every=4)
    quantized = [name for name in names if not is_kept_in_16bit(name)]
    assert len(names) == 6 * 4 + 18 * 5 + 24 * 3 == 186
    assert len(quantized) == 6 * 4 + 24 * 3 == 96
    assert len(names) - len(quantized) == 90
    assert all(".linear_attn." not in name for name in quantized)


def test_stratified_sample_is_proportional():
    counts = {"W": 100, "N1": 50, "N2": 500, "N3": 150, "R": 200}
    stages = repeated(counts)
    indices = stratified_sample(stages, num_samples=100, seed=42)
    assert len(indices) == len(set(indices)) == 100
    assert Counter(stages[index] for index in indices) == {"W": 10, "N1": 5, "N2": 50, "N3": 15, "R": 20}


def test_stratified_sample_is_deterministic():
    stages = repeated({"W": 100, "N1": 50, "N2": 500, "N3": 150, "R": 200})
    first = stratified_sample(stages, num_samples=100, seed=42)
    assert first == stratified_sample(stages, num_samples=100, seed=42)
    assert first != stratified_sample(stages, num_samples=100, seed=7)


def test_stratified_sample_fills_rounding_gaps():
    # Quotas of 3 + 3 + 3 leave one place, which is filled from the remaining samples.
    stages = repeated({"W": 333, "N2": 333, "R": 334})
    indices = stratified_sample(stages, num_samples=10, seed=42)
    assert len(indices) == len(set(indices)) == 10
    counts = Counter(stages[index] for index in indices)
    assert all(counts[stage] >= 3 for stage in ("W", "N2", "R"))


def test_stratified_sample_keeps_rare_stages():
    # A proportional quota of 50 * 1 / 1000 rounds down to zero; the stage still contributes one sample.
    stages = repeated({"N2": 999}) + ["N1"]
    indices = stratified_sample(stages, num_samples=50, seed=42)
    assert len(indices) == 50
    assert 999 in indices


def test_stratified_sample_with_few_samples():
    stages = ["W", "N1", "N2", "N2", "R"]
    assert sorted(stratified_sample(stages, num_samples=100, seed=42)) == [0, 1, 2, 3, 4]
    assert len(stratified_sample(stages, num_samples=3, seed=42)) == 3
    assert stratified_sample([], num_samples=10, seed=42) == []


def test_stratified_sample_draws_stages_in_order_of_first_appearance():
    # Quotas of 5 * 6 / 10 = 3 (N2) and 5 * 4 / 10 = 2 (W), drawn one after the other
    # from a single seeded generator.
    stages = ["N2", "W", "N2", "N2", "W", "N2", "W", "N2", "W", "N2"]
    rng = random.Random(7)
    expected = rng.sample([0, 2, 3, 5, 7, 9], 3) + rng.sample([1, 4, 6, 8], 2)
    assert stratified_sample(stages, num_samples=5, seed=7) == expected


def test_stratified_sample_fills_open_places_last():
    # Quotas of 2 + 2 + 2 leave one place, drawn from the four samples not yet selected.
    stages = repeated({"W": 3, "N2": 3, "R": 4})
    rng = random.Random(3)
    drawn = rng.sample([0, 1, 2], 2) + rng.sample([3, 4, 5], 2) + rng.sample([6, 7, 8, 9], 2)
    remaining = [index for index in range(10) if index not in drawn]
    expected = drawn + rng.sample(remaining, 1)
    assert stratified_sample(stages, num_samples=7, seed=3) == expected


def test_target_stage():
    target = staging_target("N2", rules=["N2.1"], rationale="Sleep spindles in C4-M1.")
    messages = [
        {"role": "system", "content": "prompt"},
        {"role": "user", "content": [{"type": "text", "text": "**Target epoch N**: "}]},
        {"role": "assistant", "content": f"```json\n{target}\n```"},
    ]
    assert target_stage(messages) == "N2"
    with pytest.raises(ValueError):
        target_stage(messages[:2])
    with pytest.raises(ValueError):
        target_stage(messages[:2] + [{"role": "assistant", "content": "{}"}])


def training_sample(stage: str) -> list[dict]:
    """Staging conversation with three image references and a target turn."""
    images = [f"images/rec/{epoch}_{stage}.png" for epoch in (4, 5, 6)]
    target = staging_target(stage, rules=[f"{stage}.1"])
    return staging_messages("prompt", images) + [{"role": "assistant", "content": f"```json\n{target}\n```"}]


def test_prompt_messages_leave_out_the_target_turn():
    sample = training_sample("N2")
    prompt = prompt_messages(sample)
    assert prompt == sample[:2]
    assert [message["role"] for message in prompt] == ["system", "user"]


def test_calibration_dataset_encodes_the_prompt(monkeypatch):
    hf_infer = pytest.importorskip("sleepvlm.inference.hf_infer")

    class Processor:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **options):
            return {
                "roles": [message["role"] for message in messages],
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "options": options,
            }

        def __call__(self, text, images, return_tensors):
            return {"text": text, "images": images, "return_tensors": return_tensors}

    def image_references(messages, family):
        return [part["image"] for part in messages[-1]["content"] if part["type"] == "image"]

    monkeypatch.setattr(hf_infer, "load_images", image_references)
    dataset = CalibrationDataset([training_sample("W"), training_sample("R")], Processor(), "qwen3_5")
    assert len(dataset) == 2
    assert dataset[1] == {
        "text": [
            {
                "roles": ["system", "user"],
                "tokenize": False,
                "add_generation_prompt": True,
                "options": MODEL_FAMILIES["qwen3_5"]["chat_template_kwargs"],
            }
        ],
        "images": [["images/rec/4_R.png", "images/rec/5_R.png", "images/rec/6_R.png"]],
        "return_tensors": "pt",
    }


def test_flatten_export_moves_nested_model(tmp_path):
    nested = tmp_path / "model-w4g128"
    nested.mkdir()
    (nested / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    (nested / "model.safetensors").write_bytes(b"weights")
    flatten_export(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json", "model.safetensors"]
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == {"model_type": "qwen3_5"}

    flatten_export(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json", "model.safetensors"]


def test_flatten_export_requires_one_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        flatten_export(tmp_path)


def tiny_model(nn, linear_layers: list[str]):
    """Module tree with a 1 x 1 linear layer at every dotted name."""
    root = nn.Module()
    for name in linear_layers:
        *parents, leaf = name.split(".")
        module = root
        for part in parents:
            if not hasattr(module, part):
                module.add_module(part, nn.Module())
            module = getattr(module, part)
        module.add_module(leaf, nn.Linear(1, 1))
    return root


def test_select_quantized_layers():
    nn = pytest.importorskip("torch").nn
    decoder = language_model_layers(num_blocks=24, full_attention_every=4)
    vision = ["model.visual.blocks.0.attn.qkv", "model.visual.merger.mlp.0"]
    model = tiny_model(nn, [*vision, *decoder, "lm_head"])
    model.model.language_model.add_module("norm", nn.LayerNorm(1))

    quantized = select_quantized_layers(model)
    assert quantized == [name for name in decoder if ".linear_attn." not in name]

    layer_config = build_layer_config(model, "qwen3_5")
    assert len(layer_config) == 2 + 90 + 1
    assert all(settings == {"bits": 16} for settings in layer_config.values())
    assert not set(layer_config) & set(quantized)


def test_layer_count_is_checked():
    nn = pytest.importorskip("torch").nn
    model = tiny_model(nn, language_model_layers(num_blocks=24, full_attention_every=4))
    with pytest.raises(RuntimeError, match="252"):
        build_layer_config(model, "qwen2_5_vl")
