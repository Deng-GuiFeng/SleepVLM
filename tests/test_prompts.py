import types
import pytest
import transformers

from sleepvlm import detect_model_family
from sleepvlm.inference.vllm_client import is_quantized
from sleepvlm.prompts import (
    PROMPT_NAMES,
    derive_coarse,
    derive_no_rules,
    load_prompt,
    staging_messages,
    staging_prompt_name,
    wpt_messages,
)


def test_all_prompts_load():
    for name in PROMPT_NAMES:
        text = load_prompt(name)
        assert text
        assert "\u2011" not in text
        assert "\u201c" not in text and "\u201d" not in text
    with pytest.raises(ValueError):
        load_prompt("unknown")


def test_stored_variants_match_their_derivation():
    fine = load_prompt("sft_fine")
    assert load_prompt("sft_coarse") == derive_coarse(fine)
    assert load_prompt("sft_fine_no_rules") == derive_no_rules(fine)
    assert load_prompt("sft_coarse_no_rules") == derive_coarse(derive_no_rules(fine))


def test_coarse_prompt_omits_the_rationale():
    fine, coarse = load_prompt("sft_fine"), load_prompt("sft_coarse")
    assert '"reasoning_text"' in fine and '"reasoning_text"' not in coarse
    assert "Generate the rationale" not in coarse
    assert '"applicable_rules"' in coarse and "Rule N2.1" in coarse
    assert "4.  **Format the output**:" in coarse and "5.  **" not in coarse


def test_no_rules_prompts_omit_rules_and_identifiers():
    for name in ("sft_fine_no_rules", "sft_coarse_no_rules"):
        prompt = load_prompt(name)
        assert "Rule W.1" not in prompt and "Scoring rules for each sleep stage" not in prompt
        assert '"applicable_rules"' not in prompt and "Cite rules" not in prompt
        assert "Definitions of key waveforms and events" in prompt
    assert '"reasoning_text"' in load_prompt("sft_fine_no_rules")
    assert '"reasoning_text"' not in load_prompt("sft_coarse_no_rules")


def test_prompt_selection():
    assert staging_prompt_name() == "sft_fine"
    assert staging_prompt_name(with_rationale=False) == "sft_coarse"
    assert staging_prompt_name(with_rationale=False, with_rules=False) == "sft_coarse_no_rules"


def test_message_construction():
    messages = staging_messages("system", ["a.png", "b.png", "c.png"])
    assert [m["role"] for m in messages] == ["system", "user"]
    parts = messages[1]["content"]
    assert [p["type"] for p in parts] == ["text", "image"] * 3
    assert [p["image"] for p in parts if p["type"] == "image"] == ["a.png", "b.png", "c.png"]
    with pytest.raises(ValueError):
        staging_messages("system", ["a.png"])
    assert wpt_messages("system", "a.png")[1]["content"][1] == {"type": "image", "image": "a.png"}


def test_hub_id_fallback(monkeypatch):
    def fake_from_pretrained(repo_id):
        if repo_id == "Feng613/SleepVLM-3B":
            return types.SimpleNamespace(model_type="qwen2_5_vl")
        return types.SimpleNamespace(model_type="qwen3_5", quantization_config={"bits": 4})

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake_from_pretrained)
    assert detect_model_family("Feng613/SleepVLM-3B") == "qwen2_5_vl"
    assert detect_model_family("Feng613/SleepVLM-0.8B-W4A16") == "qwen3_5"
    assert not is_quantized("Feng613/SleepVLM-3B")
    assert is_quantized("Feng613/SleepVLM-0.8B-W4A16")
