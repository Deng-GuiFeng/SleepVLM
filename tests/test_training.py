from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from transformers import AutoModelForImageTextToText, Qwen2_5_VLConfig, Qwen3_5Config  # noqa: E402

from sleepvlm.training.trainer import (  # noqa: E402
    TrainingConfig,
    attach_lora,
    is_vision_module,
    select_lora_targets,
    supervised_lm_loss,
)

CONFIG_DIR = Path(__file__).parent.parent / "configs"


def qwen2_5_vl_config(text_layers: int = 36, vision_depth: int = 32) -> Qwen2_5_VLConfig:
    """Qwen2.5-VL-3B layer layout with small hidden sizes."""
    return Qwen2_5_VLConfig(
        text_config={
            "num_hidden_layers": text_layers, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 512,
            "rope_scaling": {"type": "default", "mrope_section": [2, 3, 3], "rope_type": "default"},
        },
        vision_config={
            "depth": vision_depth, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4,
            "out_hidden_size": 64, "fullatt_block_indexes": [7, 15, 23, 31],
        },
    )


def qwen3_5_config(text_layers: int = 24, vision_depth: int = 12) -> Qwen3_5Config:
    """Qwen3.5-0.8B layer layout (three linear-attention blocks, then one full-attention block)."""
    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * (text_layers // 4)
    return Qwen3_5Config(
        text_config={
            "num_hidden_layers": text_layers, "layer_types": layer_types, "hidden_size": 64,
            "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "vocab_size": 512, "linear_num_key_heads": 4, "linear_num_value_heads": 4,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "rope_parameters": {
                "mrope_interleaved": True, "mrope_section": [3, 3, 2], "rope_type": "default",
                "rope_theta": 10000000, "partial_rotary_factor": 0.25,
            },
        },
        vision_config={
            "depth": vision_depth, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4,
            "out_hidden_size": 64,
        },
    )


def _meta_model(config):
    with torch.device("meta"):
        return AutoModelForImageTextToText.from_config(config)


@pytest.mark.parametrize(
    ("config", "with_vision", "language_only"),
    [(qwen2_5_vl_config(), 414, 252), (qwen3_5_config(), 236, 186)],
)
def test_lora_target_counts(config, with_vision, language_only):
    model = _meta_model(config)
    all_targets = select_lora_targets(model, freeze_vision_encoder=False)
    language_targets = select_lora_targets(model, freeze_vision_encoder=True)
    assert len(all_targets) == with_vision
    assert len(language_targets) == language_only
    assert not any(is_vision_module(name) for name in language_targets)
    assert not any(name.endswith("lm_head") for name in all_targets)
    modules = dict(model.named_modules())
    assert all(isinstance(modules[name], torch.nn.Linear) for name in all_targets)


@pytest.mark.parametrize("freeze_vision_encoder", [True, False])
def test_vision_encoder_trainability(freeze_vision_encoder):
    settings = TrainingConfig(
        model_path="", train_file="", output_dir="", freeze_vision_encoder=freeze_vision_encoder
    )
    model = attach_lora(AutoModelForImageTextToText.from_config(qwen2_5_vl_config(2, 2)), settings)
    vision = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and is_vision_module(n))
    other = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not is_vision_module(n))
    assert other > 0
    assert (vision == 0) == freeze_vision_encoder
    assert all("lora_" in name for name, p in model.named_parameters() if p.requires_grad)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("config", [qwen2_5_vl_config(2, 2), qwen3_5_config(4, 2)])
def test_chunked_loss_equals_model_loss(config):
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(config).to(DEVICE).eval()
    input_ids = torch.randint(10, 500, (3, 40), device=DEVICE)
    labels = input_ids.clone()
    labels[:, :25] = -100
    labels[1, 30:] = -100
    with torch.no_grad():
        reference = model(input_ids=input_ids, labels=labels).loss
        hidden_states = model.model(input_ids=input_ids)[0]
        for chunk_size in (1, 7, 1024):
            loss = supervised_lm_loss(hidden_states, model.lm_head, labels, chunk_size)
            assert torch.allclose(loss, reference, rtol=1e-5, atol=1e-6)


def test_chunked_loss_backpropagates():
    model = AutoModelForImageTextToText.from_config(qwen2_5_vl_config(2, 2)).to(DEVICE)
    input_ids = torch.randint(10, 500, (2, 16), device=DEVICE)
    weight = model.model.language_model.layers[0].mlp.up_proj.weight
    model(input_ids=input_ids, labels=input_ids).loss.backward()
    expected = weight.grad.clone()
    model.zero_grad()
    hidden_states = model.model(input_ids=input_ids)[0]
    supervised_lm_loss(hidden_states, model.lm_head, input_ids, chunk_size=5).backward()
    assert torch.allclose(weight.grad, expected, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize(
    ("name", "epochs", "batch_size", "freeze_vision_encoder"),
    [("wpt", 2, 4, False), ("sft", 15, 6, True), ("rft", 5, 6, True)],
)
def test_training_configs(name, epochs, batch_size, freeze_vision_encoder):
    config = TrainingConfig.from_yaml(CONFIG_DIR / f"{name}.yaml")
    assert config.num_train_epochs == epochs
    assert config.per_device_train_batch_size == batch_size
    assert config.freeze_vision_encoder is freeze_vision_encoder
    assert (config.lora_r, config.lora_alpha, config.lora_dropout) == (16, 32, 0.05)
    assert config.learning_rate == 1e-4
    assert config.adam_betas == (0.9, 0.95) and config.adam_epsilon == 1e-8
    assert config.weight_decay == 0.1 and config.max_grad_norm == 1.0
    assert config.warmup_ratio == 0.03 and config.lr_scheduler_type == "linear"
    assert config.gradient_accumulation_steps == 1 and config.bf16 is True
    assert config.save_steps == 1000


def test_config_overrides_and_unknown_options(tmp_path):
    config = TrainingConfig.from_yaml(CONFIG_DIR / "sft.yaml", {"model_family": "qwen3_5", "output_dir": None})
    assert config.model_family == "qwen3_5" and config.output_dir == "outputs/sft"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"model_path": "m", "train_file": "t", "output_dir": "o", "unknown": 1}))
    with pytest.raises(ValueError):
        TrainingConfig.from_yaml(path)
