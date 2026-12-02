"""Tests for request construction, engine options, and the output check of `scripts/benchmark_speed.py`."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from sleepvlm import MODEL_FAMILIES, STAGES
from sleepvlm.inference.parser import parse_staging_output
from sleepvlm.prompts import STAGING_USER_LABELS

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "benchmark_speed.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_speed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_script()


def write_images(images_dir: Path, recording: str, names: list[str]) -> None:
    """Write files whose content is `<recording>/<epoch>`."""
    directory = images_dir / recording
    directory.mkdir(parents=True)
    for name in names:
        (directory / name).write_bytes(f"{recording}/{name.split('_')[0].split('.')[0]}".encode())


def decode(url: str) -> str:
    prefix = "data:image/png;base64,"
    assert url.startswith(prefix)
    return base64.b64decode(url[len(prefix) :]).decode()


def write_model(path: Path, **config) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_script_imports_only_standard_library_and_vllm():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert "vllm" in imported
    assert imported - {"vllm"} <= set(sys.stdlib_module_names)


def test_request_format_matches_package():
    assert bench.USER_LABELS == STAGING_USER_LABELS
    assert bench.STAGES == STAGES
    assert set(bench.MODEL_FAMILIES) == set(MODEL_FAMILIES)
    for name, options in bench.MODEL_FAMILIES.items():
        assert options == {key: MODEL_FAMILIES[name][key] for key in options}
    assert bench.DEFAULT_SYSTEM_PROMPT == REPO / "sleepvlm" / "prompts" / "sft_fine.md"


def test_decoding_settings_match_inference_config():
    settings = yaml.safe_load((REPO / "configs" / "inference.yaml").read_text(encoding="utf-8"))
    assert bench.TEMPERATURE == settings["temperature"] == 1e-6
    assert bench.TOP_P == settings["top_p"] == 0.8
    assert bench.MAX_TOKENS == settings["max_tokens"] == 1024
    assert (bench.MAX_MODEL_LEN, bench.GPU_MEMORY_UTILIZATION) == (4096, 0.92)
    assert (bench.WARMUP_REQUESTS, bench.TIMED_REQUESTS_PER_SLOT) == (8, 6)


def test_list_windows_orders_epochs_numerically(tmp_path):
    write_images(tmp_path, "rec-b", ["9_W.png", "10_N1.png", "11_N2.png", "12.png", "notes.txt", "x_W.png"])
    write_images(tmp_path, "rec-a", ["0_W.png", "1_W.png", "2_N1.png"])
    (tmp_path / "summary.csv").write_text("ignored", encoding="utf-8")

    windows = bench.list_windows(tmp_path)
    assert [[path.read_text() for path in window] for window in windows] == [
        ["rec-a/0", "rec-a/1", "rec-a/2"],
        ["rec-b/9", "rec-b/10", "rec-b/11"],
        ["rec-b/10", "rec-b/11", "rec-b/12"],
    ]
    assert [window[1].parent.name for window in bench.list_windows(tmp_path, ["rec-b", "rec-a"])] == [
        "rec-b", "rec-b", "rec-a",
    ]


def test_list_windows_stops_at_limit(tmp_path):
    for recording in ("rec-a", "rec-b", "rec-c"):
        write_images(tmp_path, recording, [f"{epoch}_N2.png" for epoch in range(5)])
    assert len(bench.list_windows(tmp_path)) == 9
    assert len(bench.list_windows(tmp_path, limit=3)) == 3
    assert len(bench.list_windows(tmp_path, limit=4)) == 6
    write_images(tmp_path, "rec-d", ["0_W.png", "1_W.png"])
    assert bench.list_windows(tmp_path, ["rec-d"]) == []


def test_build_request():
    request = bench.build_request("prompt", ["url-1", "url-2", "url-3"])
    assert request[0] == {"role": "system", "content": "prompt"}
    assert request[1]["role"] == "user"
    assert request[1]["content"] == [
        {"type": "text", "text": "Preceding epoch N-1: "},
        {"type": "image_url", "image_url": {"url": "url-1"}},
        {"type": "text", "text": "**Target epoch N**: "},
        {"type": "image_url", "image_url": {"url": "url-2"}},
        {"type": "text", "text": "Subsequent epoch N+1: "},
        {"type": "image_url", "image_url": {"url": "url-3"}},
    ]


def test_image_data_url(tmp_path):
    path = tmp_path / "0_W.png"
    path.write_bytes(b"\x89PNG\r\n")
    assert bench.image_data_url(path) == "data:image/png;base64,iVBORw0K"


def test_engine_options_full_precision(tmp_path):
    model = write_model(tmp_path / "model", model_type="qwen2_5_vl")
    engine, chat = bench.engine_options(model, concurrency=256)
    assert engine == {
        "model": str(model),
        "max_model_len": 4096,
        "limit_mm_per_prompt": {"image": 3},
        "gpu_memory_utilization": 0.92,
        "max_num_seqs": 256,
        "mm_processor_kwargs": {"min_pixels": 3136, "max_pixels": 12845056},
    }
    assert chat == {}


def test_engine_options_quantized(tmp_path):
    model = write_model(tmp_path / "model", model_type="qwen3_5", quantization_config={"bits": 4})
    engine, chat = bench.engine_options(model, concurrency=16)
    assert engine["quantization"] == "gptq_marlin"
    assert engine["max_num_seqs"] == 16
    assert engine["mm_processor_kwargs"] == {"min_pixels": 4096, "max_pixels": 1310720}
    assert chat == {"chat_template_kwargs": {"enable_thinking": False}}


def test_engine_options_reject_other_models(tmp_path):
    model = write_model(tmp_path / "model", model_type="llama")
    with pytest.raises(SystemExit, match="llama"):
        bench.engine_options(model, concurrency=1)


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{\n  "reasoning_text": "x",\n  "applicable_rules": ["N2.1"],\n  "sleep_stage": "N2"\n}```',
        '{"sleep_stage": "r"}',
        '{"sleep_stage": " N3 ",}',
        '{\u201csleep_stage\u201d: \u201cW\u201d}',
        'before {"applicable_rules": ["W.1"], "sleep_stage": "W"} after',
        '```JSON\n{"sleep_stage": "N1"}\n```',
        '<think>\n\n</think>\n\n```json\n{"sleep_stage": "R"}\n```',
        '{"sleep_stage": "N4"}',
        '{"sleep_stage": 2}',
        '{"applicable_rules": ["N2.1"]}',
        "[1, 2]",
        '{"sleep_stage": "N2"',
        "no json",
        "",
    ],
)
def test_output_check_agrees_with_parser(text):
    assert bench.has_valid_stage(text) == (parse_staging_output(text).stage is not None)


def test_output_check():
    assert bench.has_valid_stage('{"sleep_stage": "N2"}')
    assert not bench.has_valid_stage('{"sleep_stage": "N4"}')
    assert not bench.has_valid_stage("no json")


class Engine:
    """Stand-in for the offline engine that records its calls."""

    created: list[Engine] = []

    def __init__(self, **options):
        self.options = options
        self.calls = []
        Engine.created.append(self)

    def chat(self, messages, sampling_params=None, **options):
        self.calls.append((messages, sampling_params, options))
        texts = ['```json\n{"applicable_rules": ["N2.1"], "sleep_stage": "N2"}\n```'] * len(messages)
        texts[0] = "unreadable"
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in texts]


def test_main_times_requests_after_warmup(tmp_path, monkeypatch, capsys):
    images = tmp_path / "images"
    write_images(images, "rec-a", [f"{epoch}_N2.png" for epoch in range(6)])
    write_images(images, "rec-b", [f"{epoch}_W.png" for epoch in range(12)])
    model = write_model(tmp_path / "model", model_type="qwen3_5", quantization_config={"bits": 4})
    prompt = tmp_path / "prompt.md"
    prompt.write_text("system prompt\n", encoding="utf-8")
    output = tmp_path / "speed" / "summary.json"

    engine_module = ModuleType("vllm")
    engine_module.LLM = Engine
    engine_module.SamplingParams = lambda **options: options
    monkeypatch.setitem(sys.modules, "vllm", engine_module)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_speed.py", "--model_path", str(model), "--images", str(images),
        "--system_prompt", str(prompt), "--concurrency", "2", "--output", str(output),
    ])
    Engine.created.clear()
    bench.main()

    (engine,) = Engine.created
    assert engine.options["max_num_seqs"] == 2
    assert engine.options["quantization"] == "gptq_marlin"
    (warmup, warmup_sampling, warmup_options), (timed, sampling, options) = engine.calls
    assert warmup_sampling == sampling == {"temperature": 1e-6, "top_p": 0.8, "max_tokens": 1024}
    assert warmup_options == options == {"chat_template_kwargs": {"enable_thinking": False}}

    # 4 + 10 windows: the first 8 warm up the engine; the 12 timed requests continue from
    # the ninth window and wrap around.
    targets = [f"rec-a/{epoch}" for epoch in range(1, 5)] + [f"rec-b/{epoch}" for epoch in range(1, 11)]
    assert [decode(request[1]["content"][3]["image_url"]["url"]) for request in warmup] == targets[:8]
    assert [decode(request[1]["content"][3]["image_url"]["url"]) for request in timed] == [
        targets[(8 + index) % 14] for index in range(12)
    ]
    assert all(request[0] == {"role": "system", "content": "system prompt"} for request in warmup + timed)
    assert [decode(part["image_url"]["url"]) for part in timed[0][1]["content"][1::2]] == [
        "rec-b/4", "rec-b/5", "rec-b/6",
    ]

    summary = json.loads(capsys.readouterr().out)
    assert summary == json.loads(output.read_text(encoding="utf-8"))
    assert set(summary) == {
        "model", "concurrency", "num_requests", "seconds", "epochs_per_second", "valid_output_share",
    }
    assert (summary["model"], summary["concurrency"], summary["num_requests"]) == (str(model), 2, 12)
    assert summary["valid_output_share"] == round(11 / 12, 4)
    assert summary["epochs_per_second"] > 0
