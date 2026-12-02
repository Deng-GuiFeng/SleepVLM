"""Inference through the OpenAI-compatible API of a vLLM server."""

from __future__ import annotations

import argparse
import base64
import contextlib
import itertools
import json
import os
import shlex
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import requests
from tqdm import tqdm

from sleepvlm import MODEL_FAMILIES, detect_model_family
from sleepvlm.inference.parser import staging_record
from sleepvlm.prompts import staging_messages

DEFAULT_MAX_MODEL_LEN = 6144


def image_data_url(path: str | Path) -> str:
    """Encode a PNG file as a base64 data URL."""
    payload = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Convert local image references into `image_url` content parts."""
    converted = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [
                {"type": "image_url", "image_url": {"url": image_data_url(part["image"])}}
                if part.get("type") == "image"
                else part
                for part in content
            ]
        converted.append({"role": message["role"], "content": content})
    return converted


def is_quantized(model_path: str | Path) -> bool:
    """Return whether `config.json` of the model (local directory or Hub ID) defines `quantization_config`."""
    config_file = Path(model_path) / "config.json"
    if config_file.is_file():
        return "quantization_config" in json.loads(config_file.read_text(encoding="utf-8"))
    from transformers import AutoConfig

    return hasattr(AutoConfig.from_pretrained(str(model_path)), "quantization_config")


def serve_arguments(model_path: str | Path, port: int = 8000, max_model_len: int = DEFAULT_MAX_MODEL_LEN) -> list[str]:
    """Return the `vllm serve` command line for a SleepVLM checkpoint."""
    bounds = MODEL_FAMILIES[detect_model_family(model_path)]
    arguments = [
        "vllm", "serve", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--limit-mm-per-prompt", json.dumps({"image": 3}),
        "--mm-processor-kwargs",
        json.dumps({"min_pixels": bounds["min_pixels"], "max_pixels": bounds["max_pixels"]}),
    ]
    if is_quantized(model_path):
        arguments += ["--quantization", "gptq_marlin"]
    return arguments


class VLLMServer:
    """Run a vLLM server for the duration of a `with` block (POSIX systems).

    Args:
        model_path: Model directory to serve.
        port: Local port of the server.
        launcher: Command prefix that makes `vllm` available, e.g.
            `conda run --no-capture-output -n vllm`. Empty when `vllm` is on `PATH`.
        extra_args: Additional `vllm serve` arguments.
        log_path: File that receives the server log.
        startup_timeout: Seconds to wait for the server to become ready.
    """

    def __init__(
        self,
        model_path: str | Path,
        port: int = 8000,
        launcher: str = "",
        extra_args: list[str] | None = None,
        log_path: str | Path | None = None,
        startup_timeout: int = 1800,
    ):
        self.port = port
        self.command = shlex.split(launcher) + serve_arguments(model_path, port) + list(extra_args or [])
        self.log_path = Path(log_path) if log_path else None
        self.startup_timeout = startup_timeout
        self.process: subprocess.Popen | None = None
        self._log = None
        self.api_base = f"http://127.0.0.1:{port}/v1"

    def __enter__(self) -> "VLLMServer":
        self._log = open(self.log_path, "w", encoding="utf-8") if self.log_path else None
        self.process = subprocess.Popen(
            self.command, stdout=self._log or subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True
        )
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM server exited with code {self.process.returncode}.")
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/health", timeout=5).status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(5)
        self.__exit__(None, None, None)
        raise TimeoutError(f"vLLM server not ready after {self.startup_timeout} s.")

    def __exit__(self, *exc_info) -> None:
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        if self._log is not None:
            self._log.close()


class VLLMClient:
    """Chat-completion client for one or more vLLM servers.

    Args:
        api_base: Base URL(s) such as `http://127.0.0.1:8000/v1`. Requests are
            distributed across several servers in turn.
        model_path: Served model directory; selects the processor bounds and
            chat-template options of its model family.
        timeout: Request timeout in seconds.
        max_attempts: Attempts per request before an error is raised.
    """

    def __init__(
        self,
        api_base: str | list[str],
        model_path: str | Path,
        timeout: int = 600,
        max_attempts: int = 3,
    ):
        self.api_bases = [api_base] if isinstance(api_base, str) else list(api_base)
        self._next_base = itertools.cycle(self.api_bases)
        family = MODEL_FAMILIES[detect_model_family(model_path)]
        self.request_options = {
            "mm_processor_kwargs": {"min_pixels": family["min_pixels"], "max_pixels": family["max_pixels"]}
        }
        if family["chat_template_kwargs"]:
            self.request_options["chat_template_kwargs"] = family["chat_template_kwargs"]
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.session = requests.Session()
        self.session.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=256))
        self.model = self._served_model_name()

    def _served_model_name(self) -> str:
        response = self.session.get(f"{self.api_bases[0]}/models", timeout=self.timeout)
        response.raise_for_status()
        return response.json()["data"][0]["id"]

    def complete(
        self,
        messages: list[dict],
        temperature: float = 1e-6,
        top_p: float = 0.8,
        max_tokens: int = 1024,
        n: int = 1,
        seed: int | None = None,
    ) -> dict:
        """Send one chat request and return `{"outputs": [...], "prompt_tokens": int}`."""
        payload = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "n": n,
            **self.request_options,
        }
        if seed is not None:
            payload["seed"] = seed
        for attempt in range(self.max_attempts):
            api_base = next(self._next_base)
            try:
                response = self.session.post(f"{api_base}/chat/completions", json=payload, timeout=self.timeout)
                if response.status_code < 500:
                    response.raise_for_status()
                    body = response.json()
                    return {
                        "outputs": [choice["message"]["content"] or "" for choice in body["choices"]],
                        "prompt_tokens": body["usage"]["prompt_tokens"],
                    }
            except (requests.ConnectionError, requests.Timeout):
                pass
            if attempt + 1 < self.max_attempts:
                time.sleep(2**attempt)
        raise RuntimeError(f"Request failed after {self.max_attempts} attempts.")

    def complete_many(
        self,
        conversations: list[list[dict]],
        num_workers: int = 64,
        progress: str | None = "Inference",
        **sampling,
    ) -> list[dict]:
        """Send many chat requests concurrently; results keep the input order."""
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(self.complete, messages, **sampling) for messages in conversations]
            return [future.result() for future in tqdm(futures, desc=progress, disable=progress is None)]

    def stage_windows(
        self,
        windows: list[dict],
        system_prompt: str,
        num_workers: int = 64,
        **sampling,
    ) -> list[dict]:
        """Stage every window and return one inference record per window."""
        conversations = [staging_messages(system_prompt, window["images"]) for window in windows]
        results = self.complete_many(conversations, num_workers=num_workers, **sampling)
        return [staging_record(window, result["outputs"][0]) for window, result in zip(windows, results)]


def add_vllm_arguments(parser: argparse.ArgumentParser, defaults: dict | None = None) -> None:
    """Add the options that select a running vLLM server or start one."""
    defaults = defaults or {}
    group = parser.add_argument_group("vLLM server")
    group.add_argument("--api_base", nargs="+", default=defaults.get("api_base"),
                       help="URL(s) of running vLLM servers (default: http://127.0.0.1:<port>/v1)")
    group.add_argument("--serve", action="store_true",
                       help="start a vLLM server for --model_path for the duration of the run")
    group.add_argument("--vllm_launcher", default=defaults.get("vllm_launcher", ""),
                       help='command prefix that makes `vllm` available, e.g. "conda run --no-capture-output -n vllm"')
    group.add_argument("--port", type=int, default=defaults.get("port", 8000), help="port of the local vLLM server")
    group.add_argument("--num_workers", type=int, default=defaults.get("num_workers", 64),
                       help="concurrent requests")


@contextlib.contextmanager
def open_vllm_client(
    model_path: str | Path,
    api_base: list[str] | None = None,
    serve: bool = False,
    launcher: str = "",
    port: int = 8000,
    log_path: str | Path | None = None,
) -> Iterator[VLLMClient]:
    """Yield a client for running servers, or for a server started for the duration of the block."""
    if not serve:
        yield VLLMClient(api_base or [f"http://127.0.0.1:{port}/v1"], model_path)
        return
    with VLLMServer(model_path, port=port, launcher=launcher, log_path=log_path) as server:
        yield VLLMClient(server.api_base, model_path)
