# Deployment

This guide covers high-throughput inference with vLLM, post-training quantization, and the speed benchmark.

## Released models

| Model | Base model | Precision | Size | License |
| :--- | :--- | :---: | :---: | :--- |
| [SleepVLM-3B](https://huggingface.co/Feng613/SleepVLM-3B) | Qwen2.5-VL-3B-Instruct | BF16 | 7.1 GB | Qwen Research License |
| [SleepVLM-3B-W4A16](https://huggingface.co/Feng613/SleepVLM-3B-W4A16) | Qwen2.5-VL-3B-Instruct | W4A16 | 3.2 GB | Qwen Research License |
| [SleepVLM-0.8B](https://huggingface.co/Feng613/SleepVLM-0.8B) | Qwen3.5-0.8B | BF16 | 1.7 GB | Apache-2.0 |
| [SleepVLM-0.8B-W4A16](https://huggingface.co/Feng613/SleepVLM-0.8B-W4A16) | Qwen3.5-0.8B | W4A16 | 1.2 GB | Apache-2.0 |

Size is the disk footprint of the model directory (`du -sh <model directory>`).

```bash
hf download Feng613/SleepVLM-3B --local-dir models/SleepVLM-3B
```

## vLLM runtime

Install vLLM in a dedicated Conda environment:

```bash
conda create -n vllm python=3.12 -y && conda activate vllm
pip install vllm==0.25.1 torch==2.11.0 transformers==5.14.1
```

Start one server per model:

```bash
# Qwen2.5-VL-3B-based models
vllm serve models/SleepVLM-3B --port 8000 --max-model-len 6144 \
    --limit-mm-per-prompt '{"image": 3}' \
    --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 12845056}'

# Qwen3.5-0.8B-based models
vllm serve models/SleepVLM-0.8B --port 8000 --max-model-len 6144 \
    --limit-mm-per-prompt '{"image": 3}' \
    --mm-processor-kwargs '{"min_pixels": 4096, "max_pixels": 1310720}'

# W4A16 models: add
#   --quantization gptq_marlin
```

These processor pixel bounds encode each 448 × 224 waveform image at native resolution into 128 visual tokens (`Qwen2.5-VL-3B`) or 98 visual tokens (`Qwen3.5-0.8B`).

**Managed server lifecycle (`--serve`).** Passing `--serve` to `scripts/infer.py`, `scripts/run_rft.py sample`, or the `occlusion generate` and `wpt-readout generate` steps of `scripts/analyze_rationale.py` automatically launches a local vLLM server with the flags above and terminates it upon completion (`scripts/select_checkpoint.py` manages one server per checkpoint). Use `--vllm_launcher` (or `vllm_launcher` in `configs/inference.yaml` and `configs/analysis.yaml`) to invoke `vllm` across Conda environments, e.g., `--vllm_launcher "conda run --no-capture-output -n vllm"`.

## Inference

`scripts/infer.py` sends the three-image staging requests to the server and writes one record per epoch:

```bash
python scripts/infer.py --backend vllm --model_path models/SleepVLM-3B \
    --api_base http://127.0.0.1:8000/v1 \
    --images data/MASS-SS1/images --output outputs/predictions/MASS-SS1.jsonl
```

| Setting | Value |
| :--- | :--- |
| Temperature | 1e-6 |
| Top-p | 0.8 |
| Maximum new tokens | 1,024 (4,096 for waveform readouts) |
| Chat template (Qwen3.5-0.8B) | `enable_thinking=False` |

The client selects the processor bounds and chat-template options from the model family in `config.json`. Several servers can be used at once by passing more than one URL to `--api_base`; `--num_workers` sets the number of concurrent requests. An interrupted run resumes from the records already present in the output file.

Each line of the output file is a JSON record:

| Field | Content |
| :--- | :--- |
| `id` | `<recording>#<epoch>` |
| `dataset`, `recording`, `epoch` | Test set, recording identifier, and epoch index of the staged epoch |
| `stage` | Annotated stage, or `null` for unannotated recordings |
| `images` | Paths of the preceding, target, and subsequent epoch images |
| `output` | Raw model output |
| `pred_stage`, `applicable_rules`, `reasoning_text` | Stage, rule identifiers, and rationale parsed from the output |
| `parse_error` | Reason when the output holds no valid stage, otherwise `null` |

`scripts/evaluate.py` and all sub-commands of `scripts/analyze_rationale.py` read these files.

For single-GPU local inference without launching a server, pass `--backend hf` to run deterministic greedy decoding via Hugging Face Transformers.

When called from Python:

```python
from sleepvlm.inference.vllm_client import VLLMClient
from sleepvlm.prompts import load_prompt, staging_messages

client = VLLMClient("http://127.0.0.1:8000/v1", "models/SleepVLM-3B")
messages = staging_messages(load_prompt("sft_fine"), ["prev.png", "curr.png", "next.png"])
print(client.complete(messages)["outputs"][0])
```

## Post-training quantization

`scripts/quantize.py` quantizes a merged checkpoint to W4A16 (4-bit integer weights, 16-bit floating-point activations) with [Intel AutoRound](https://github.com/intel/auto-round):

```bash
python scripts/quantize.py --model_path outputs/sft/selected --output_dir outputs/sft/selected-W4A16
```

| Setting | Value |
| :--- | :--- |
| Calibration set | 5,000 stage-stratified epochs from the SFT training set |
| Sequence length | 3,140 tokens |
| Group size | 128 |
| Optimization iterations | 200 |
| Quantized modules, Qwen2.5-VL-3B | All linear layers in the 36 language-model blocks (252 linear modules) |
| Quantized modules, Qwen3.5-0.8B | Query, key, value, and output projections in the 6 full-attention blocks, and gate, up, and down projections in all 24 MLP blocks (96 of 237 linear modules) |
| Kept in 16-bit floating point | Vision encoder and language-model output head; for Qwen3.5-0.8B, also the gated-delta token-mixing modules of its 18 linear-attention blocks |

Defaults are defined in `configs/quantization.yaml`.

## Speed benchmark

`scripts/benchmark_speed.py` measures completed epochs per second with the vLLM offline engine. It depends only on vLLM and runs in the vLLM environment:

```bash
python scripts/benchmark_speed.py --model_path models/SleepVLM-3B --images data/MASS-SS1/images --concurrency 256
```

Requests are three-image staging prompts with the decoding settings above and a context length of 4,096 tokens. Images are encoded before timing; after a warm-up, the reported speed is the number of completed requests divided by the wall-clock time, excluding waveform rendering and output parsing.

| Model | Speed on one NVIDIA RTX 5090 at 256 concurrent requests |
| :--- | :---: |
| SleepVLM-3B | 9.4 epochs/s |
| SleepVLM-3B-W4A16 | 9.9 epochs/s |
| SleepVLM-0.8B | 14.3 epochs/s |
| SleepVLM-0.8B-W4A16 | 13.8 epochs/s |
