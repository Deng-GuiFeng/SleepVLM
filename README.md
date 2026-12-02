<p align="center">
  <img src="assets/logo.png" alt="SleepVLM" width="200">
</p>

<h1 align="center">SleepVLM</h1>

<p align="center">
  <strong>A Rule-Grounded Vision-Language Model for Auditable Sleep Staging</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.26738">Paper</a> &nbsp;|&nbsp;
  <a href="SleepVLM_Supplementary_Material.pdf">Supplementary Material</a> &nbsp;|&nbsp;
  <a href="https://github.com/Deng-GuiFeng/MASS-EX">MASS-EX Dataset</a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/collections/Feng613/sleepvlm">Model Weights</a>
</p>

SleepVLM performs automated sleep staging directly from rendered polysomnography (PSG) waveform images, mirroring visual scoring on a clinical display. For each 30-s epoch, the model predicts the sleep stage (W, N1, N2, N3, R), cites the applicable American Academy of Sleep Medicine (AASM) scoring rule identifiers, and generates a natural-language rationale grounded in channel-level waveform evidence—allowing every decision to be audited against both the clinical rules and the underlying traces.

<p align="center">
  <img src="assets/overview.png" alt="Overview of SleepVLM" width="820">
</p>

SleepVLM adapts a vision-language backbone via low-rank adaptation (LoRA) in two stages:

1. **Waveform-perceptual pre-training (WPT)** trains the vision encoder and language model on single-epoch waveform images to read per-second spectral band powers and signal amplitudes directly from rendered traces, requiring no manual annotations.
2. **Rule-grounded supervised fine-tuning (SFT)** freezes the vision encoder and trains the language model on three consecutive epoch images (*N*−1, *N*, *N*+1) with the complete 15-rule AASM set in the system prompt to generate the rationale, applicable rule identifiers, and sleep stage for the target epoch.

<p align="center">
  <img src="assets/examples.png" alt="Example outputs of SleepVLM" width="820">
</p>

## Model Zoo

| Model | Base Model | Precision | Size | Throughput | κ MASS-SS1 | κ ZUAMHCS | κ ABC | κ DCSM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [SleepVLM-3B](https://huggingface.co/Feng613/SleepVLM-3B) | Qwen2.5-VL-3B-Instruct | BF16 | 7.1 GB | 9.4 epochs/s | 0.767 | 0.743 | 0.640 | 0.717 |
| [SleepVLM-3B-W4A16](https://huggingface.co/Feng613/SleepVLM-3B-W4A16) | Qwen2.5-VL-3B-Instruct | W4A16 | 3.2 GB | 9.9 epochs/s | 0.757 | 0.727 | 0.627 | 0.700 |
| [SleepVLM-0.8B](https://huggingface.co/Feng613/SleepVLM-0.8B) | Qwen3.5-0.8B | BF16 | 1.7 GB | 14.3 epochs/s | 0.761 | 0.749 | 0.624 | 0.698 |
| [SleepVLM-0.8B-W4A16](https://huggingface.co/Feng613/SleepVLM-0.8B-W4A16) | Qwen3.5-0.8B | W4A16 | 1.2 GB | 13.8 epochs/s | 0.760 | 0.739 | 0.620 | 0.687 |

κ denotes Cohen's kappa over the pooled epochs of each test set (MASS-SS1: held-out test set; ZUAMHCS, ABC, and DCSM: external test sets). Throughput is measured with vLLM on a single NVIDIA RTX 5090 GPU at 256 concurrent requests. W4A16 checkpoints quantize language-model weights to 4-bit integers with 16-bit floating-point activations via Intel AutoRound.

## Installation & Quick Start

`environment.yml` sets up the primary environment for preprocessing, training, quantization, rationale analysis, and local Transformers inference (Python 3.12, PyTorch 2.9.1, Transformers 5.2.0):

```bash
git clone --recurse-submodules https://github.com/Deng-GuiFeng/SleepVLM.git
cd SleepVLM
conda env create -f environment.yml && conda activate sleepvlm
```

For high-throughput batch serving, install [vLLM](https://github.com/vllm-project/vllm) in a dedicated Conda environment as documented in [docs/deployment.md](docs/deployment.md).

Run single-epoch local inference on the bundled three-epoch example (`MASS-SS1/01-01-0053#926`):

```bash
hf download Feng613/SleepVLM-3B --local-dir models/SleepVLM-3B

python scripts/infer.py --backend hf --model_path models/SleepVLM-3B \
    --epoch_images assets/quickstart/epoch_prev.png assets/quickstart/epoch_curr.png assets/quickstart/epoch_next.png
```

The command stages the central target epoch (`epoch_curr.png`) using its preceding and subsequent epochs as temporal context, printing the raw generation (`output`) alongside the parsed `pred_stage`, `applicable_rules`, and `reasoning_text`. Reference output is provided in [`assets/quickstart/expected_output.json`](assets/quickstart/expected_output.json):

```json
{
  "reasoning_text": "In the target epoch N, the EEG channels (F4-M1 yellow, C4-M1 green, O2-M1 red) exhibit low-amplitude mixed-frequency (LAMF) activity ... The EOG channels (LOC cyan, ROC magenta) display multiple conjugate, irregular, sharply peaked eye movements with initial deflections lasting <500 ms, characteristic of rapid eye movements (REMs) ...",
  "applicable_rules": ["R.1"],
  "sleep_stage": "R"
}
```

## Data Preparation

SleepVLM processes six AASM-recommended PSG channels (`F4`, `C4`, `O2`, `LOC`, `ROC`, `Chin`). `scripts/preprocess.py` filters raw signals, resamples them to 100 Hz, and renders each 30-s epoch as a standardized 448 × 224 waveform image. Built-in loaders support MASS, ABC, DCSM, and custom EDF recordings; see [docs/data.md](docs/data.md) for dataset access, directory layouts, and custom channel mapping.

```bash
# MASS-SS3 with sleep-stage annotations (SFT training and validation)
python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/SS3 --output_dir data/MASS-SS3

# MASS-SS2 as unannotated data with per-second WPT targets (repeat for SS4 and SS5)
python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/SS2 --output_dir data/MASS-SS2 \
    --unannotated --wpt_targets

# Build JSONL training files
python scripts/prepare_data.py --stage wpt --output_dir data/wpt
python scripts/prepare_data.py --stage sft --output_dir data/sft
```

SFT supervision comes from [MASS-EX](https://github.com/Deng-GuiFeng/MASS-EX) (included as a git submodule on MASS-SS3): 5 training subjects carry fine-grained annotations (stage, rule identifiers, and expert-annotated rationale), 45 carry coarse annotations (stage and rule identifiers), and 12 validation subjects carry coarse annotations (`configs/splits/mass_ex.json`).

## Training

Stage configurations live in `configs/wpt.yaml` and `configs/sft.yaml`; any parameter can be overridden via CLI flags. The example below runs on 8 GPUs:

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen2.5-VL-3B-Instruct

# 1. Waveform-perceptual pre-training (WPT)
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/wpt.yaml
python scripts/merge_lora.py --adapter outputs/wpt/checkpoint-<step> \
    --base_model models/Qwen2.5-VL-3B-Instruct --output_dir outputs/wpt/merged

# 2. Rule-grounded supervised fine-tuning (SFT)
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/sft.yaml

# 3. Validation checkpoint selection (highest pooled Cohen's kappa)
python scripts/select_checkpoint.py --run_dir outputs/sft --base_model outputs/wpt/merged \
    --images data/MASS-SS3/images --vllm_launcher "conda run --no-capture-output -n vllm"
```

Replace `checkpoint-<step>` with the final step directory in `outputs/wpt/`. `scripts/select_checkpoint.py` merges each saved SFT adapter into the WPT backbone, evaluates it on the 12 validation subjects (`--vllm_launcher` invokes `vllm` from a separate environment, or pass `--backend hf` for Transformers), and saves the best model to `outputs/sft/selected`.

To train the 0.8B backbone, pass `--model_family qwen3_5` with `Qwen/Qwen3.5-0.8B`. An optional third stage, rejection sampling fine-tuning (RFT), is implemented in `scripts/run_rft.py` and `configs/rft.yaml`. Full commands for all ablations and model variants are provided in [docs/reproduction.md](docs/reproduction.md).

## Inference and Evaluation

```bash
# Against a running vLLM server (or add --serve to launch one automatically):
python scripts/infer.py --backend vllm --model_path models/SleepVLM-3B \
    --api_base http://127.0.0.1:8000/v1 \
    --images data/MASS-SS1/images --output outputs/predictions/MASS-SS1.jsonl

python scripts/evaluate.py --predictions outputs/predictions/MASS-SS1.jsonl --output outputs/metrics.json
```

`scripts/infer.py` outputs one JSON record per target epoch containing the ground-truth label, raw generation, and parsed `pred_stage`, `applicable_rules`, and `reasoning_text`. `scripts/evaluate.py` computes pooled accuracy, macro-F1, Cohen's kappa, and per-stage F1 with 95% confidence intervals from 1,000 recording-level bootstrap resamples, along with the unweighted mean across test sets.

## Quantization and Benchmarking

```bash
python scripts/quantize.py --model_path models/SleepVLM-3B --output_dir outputs/SleepVLM-3B-W4A16

# Run inside the vLLM environment:
python scripts/benchmark_speed.py --model_path models/SleepVLM-3B --images data/MASS-SS1/images
```

`scripts/quantize.py` runs architecture-aware W4A16 post-training quantization with Intel AutoRound, and `scripts/benchmark_speed.py` benchmarks offline vLLM throughput. See [docs/deployment.md](docs/deployment.md) for serving and quantization details.

## Rationale Analyses

`scripts/analyze_rationale.py` provides five sub-commands for rationale and pre-training evaluation (see [docs/reproduction.md](docs/reproduction.md)):

| Sub-command | Description |
| :--- | :--- |
| `rule-audit` | LLM-judged mention rates across 11 stage-defining AASM onset criteria |
| `expert-sample` | Stage-stratified sampling of target epochs for blinded expert evaluation |
| `attention` | Token-to-image attention alignment across channels, detected waveform events, and adjacent epochs |
| `occlusion` | Stage-change and feature-withdrawal rates under channel-group and adjacent-epoch occlusion |
| `wpt-readout` | Per-second spectral band-power and amplitude readout accuracy after WPT |

## Repository Structure

```text
configs/      Stage configs (WPT, SFT, RFT, inference, quantization, analysis) and MASS-EX subject split
sleepvlm/     Core package: data, prompts, training, inference, evaluation, analysis, quantization
scripts/      CLI entry points and Slurm job templates (scripts/slurm/)
tests/        Unit test suite (pytest)
docs/         Data preparation, reproduction, and deployment guides
MASS-EX/      Expert-annotated sleep staging dataset (git submodule)
```

## Citation

```bibtex
@article{deng2026sleepvlm,
  title   = {{SleepVLM}: A Rule-Grounded Vision-Language Model for Auditable Sleep Staging},
  author  = {Deng, Guifeng and Wang, Pan and Niu, Mengfan and Wang, Jiquan and Rao, Shuying and Xie, Junyi and
             Chen, Xi'ang and Zhao, Sha and Pan, Gang and Guo, Wanjun and Li, Jianjun and Li, Tao and Jiang, Haiteng},
  journal = {arXiv preprint arXiv:2603.26738},
  year    = {2026}
}
```

If you use the MASS-EX annotations, please also cite the [MASS-EX dataset](https://doi.org/10.5281/zenodo.19087197).

## License

Code in this repository is released under the [Apache License 2.0](LICENSE). `SleepVLM-3B` and `SleepVLM-3B-W4A16` are derived from `Qwen2.5-VL-3B-Instruct` and distributed under the Qwen Research License; `SleepVLM-0.8B` and `SleepVLM-0.8B-W4A16` are derived from `Qwen3.5-0.8B` and distributed under the Apache License 2.0. Underlying PSG datasets (MASS, ABC, DCSM) remain subject to their respective data use agreements.

SleepVLM is intended solely for research and is not a medical device; its outputs must not be used for clinical diagnosis or patient care.
