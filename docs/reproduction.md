# Reproduction

This guide lists the commands for training SleepVLM, its variants, and the analyses of its outputs. Data preparation is described in [data.md](data.md) and the vLLM runtime in [deployment.md](deployment.md). Commands assume eight GPUs for training; Slurm templates are provided in `scripts/slurm/`.

Commands that generate via vLLM accept `--serve` to launch a managed server for the duration of the run, and `--vllm_launcher` when vLLM resides in a dedicated Conda environment (see [deployment.md](deployment.md)); omitting `--serve` connects to an existing server at `--api_base`.

## SleepVLM

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen2.5-VL-3B-Instruct

# Waveform-perceptual pre-training (WPT) on MASS-SS2, MASS-SS4, and MASS-SS5
python scripts/prepare_data.py --stage wpt --output_dir data/wpt
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/wpt.yaml
python scripts/merge_lora.py --adapter outputs/wpt/checkpoint-<step> \
    --base_model models/Qwen2.5-VL-3B-Instruct --output_dir outputs/wpt/merged

# Rule-grounded supervised fine-tuning (SFT) on MASS-EX
python scripts/prepare_data.py --stage sft --output_dir data/sft
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/sft.yaml

# Checkpoint selection on the 12 validation subjects
python scripts/select_checkpoint.py --run_dir outputs/sft --base_model outputs/wpt/merged \
    --images data/MASS-SS3/images --vllm_launcher "conda run --no-capture-output -n vllm"
```

Replace `checkpoint-<step>` with the final step directory in `outputs/wpt/`.

| Stage | Config | Epochs | Per-GPU batch | Trainable modules | Checkpoint |
| :--- | :--- | :---: | :---: | :--- | :--- |
| WPT | `configs/wpt.yaml` | 2 | 4 | LoRA on all linear layers of the vision encoder and language model | End of training |
| SFT | `configs/sft.yaml` | 15 | 6 | LoRA on all linear layers of the language model; vision encoder frozen | Saved every 1,000 steps; highest validation kappa |

Both stages use LoRA (rank 16, alpha 32, dropout 0.05), AdamW (β1 0.9, β2 0.95, ε 1e-8), a learning rate of 1e-4 with 3% linear warm-up and linear decay, weight decay 0.1, gradient clipping at 1.0, and bfloat16 mixed precision.

## Evaluation

```bash
for dataset in MASS-SS1 ABC DCSM; do
    python scripts/infer.py --backend vllm --serve --model_path outputs/sft/selected \
        --images data/$dataset/images --output outputs/predictions/$dataset.jsonl
done
python scripts/evaluate.py --predictions outputs/predictions/*.jsonl --output outputs/metrics.json
```

## Model variants

Each variant changes only the options listed; all other settings are as above.

| Variant | Change |
| :--- | :--- |
| Zero-shot base model | `scripts/infer.py --model_path models/Qwen2.5-VL-3B-Instruct` (no training) |
| Without WPT | SFT with `--model_path models/Qwen2.5-VL-3B-Instruct`; checkpoint selection with the same `--base_model` |
| Without rule grounding | `scripts/prepare_data.py --stage sft --no-rules`; inference and checkpoint selection with `--prompt sft_fine_no_rules` |
| Without coarse annotations | `scripts/prepare_data.py --stage sft --tracks fine` |
| Without coarse annotations and WPT | Both changes above |
| With rejection sampling fine-tuning | Third training stage, see below |
| Qwen3.5-0.8B base model | `--model_family qwen3_5` with `--model_path models/Qwen3.5-0.8B` for WPT, and the merged WPT model for SFT |

Example for the variant without rule grounding:

```bash
python scripts/prepare_data.py --stage sft --no-rules --output_dir data/sft_no_rules
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/sft.yaml \
    --train_file data/sft_no_rules/train.jsonl --output_dir outputs/sft_no_rules
python scripts/select_checkpoint.py --run_dir outputs/sft_no_rules --base_model outputs/wpt/merged \
    --images data/MASS-SS3/images --prompt sft_fine_no_rules
```

Example for the Qwen3.5-0.8B base model:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B

accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/wpt.yaml \
    --model_family qwen3_5 --model_path models/Qwen3.5-0.8B --output_dir outputs/wpt_qwen3_5
python scripts/merge_lora.py --adapter outputs/wpt_qwen3_5/checkpoint-<step> \
    --base_model models/Qwen3.5-0.8B --output_dir outputs/wpt_qwen3_5/merged
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/sft.yaml \
    --model_family qwen3_5 --model_path outputs/wpt_qwen3_5/merged --output_dir outputs/sft_qwen3_5
python scripts/select_checkpoint.py --run_dir outputs/sft_qwen3_5 --base_model outputs/wpt_qwen3_5/merged \
    --images data/MASS-SS3/images
```

On NVIDIA Hopper GPUs, also install `tilelang` in the training environment for `Qwen3.5-0.8B` linear-attention backward kernels.

## Rejection sampling fine-tuning

RFT extends rationale supervision to the coarse-annotated subjects. The selected SFT model samples 60 responses per epoch (temperature 1.0, top-p 1.0); responses whose stage and rule identifiers match the annotation and whose rationale is written in English are eligible, and for each epoch the eligible response with the smallest perplexity gain (rationale perplexity with the images minus rationale perplexity with the system prompt alone) is kept. The kept responses are mixed with the fine-grained annotations, and the selected SFT model is fine-tuned for five epochs.

```bash
python scripts/run_rft.py sample --model_path outputs/sft/selected --serve
python scripts/run_rft.py select --model_path outputs/sft/selected
python scripts/run_rft.py mix
accelerate launch --multi_gpu --num_processes 8 scripts/train.py --config configs/rft.yaml
python scripts/merge_lora.py --adapter outputs/rft/checkpoint-<step> \
    --base_model outputs/sft/selected --output_dir outputs/rft/merged
```

## Quantization and speed

```bash
python scripts/quantize.py --model_path outputs/sft/selected --output_dir outputs/sft/selected-W4A16

# In the vLLM environment
python scripts/benchmark_speed.py --model_path outputs/sft/selected-W4A16 --images data/MASS-SS1/images \
    --concurrency 256
```

## Rationale analyses

All analyses read the prediction files written by `scripts/infer.py`. Defaults are defined in `configs/analysis.yaml`.

### Rule audit

A judge model (`qwen3.6-plus` on Alibaba Cloud Model Studio; put its API key and base URL in `.env`, see `.env.example`) decides for each rationale whether it affirms each criterion of the ground-truth stage, answering *yes*, *no*, or *ambiguous*. Eleven stage-defining criteria are derived from the seven stage-onset rules W.1, W.2, N1.1, N1.2, N2.1, N3.1, and R.1. The mention rate of a criterion is the share of *yes* among *yes* and *no* verdicts. `stats` reports the mention rates per test set and averaged across test sets with bootstrap confidence intervals, and compares the rates of correctly classified and misclassified epochs within recordings.

```bash
python scripts/analyze_rationale.py rule-audit judge --predictions outputs/predictions/*.jsonl \
    --verdicts outputs/audit/verdicts.jsonl
python scripts/analyze_rationale.py rule-audit stats --verdicts outputs/audit/verdicts.jsonl \
    --output outputs/audit/statistics.json --table outputs/audit/table.csv
```

### Expert rating sample

```bash
python scripts/analyze_rationale.py expert-sample --predictions outputs/predictions/MASS-SS1.jsonl \
    --output outputs/expert_sample.csv
```

Ten target epochs are drawn from each recording by stage-stratified random sampling with the largest-remainder method.

### Attention

`extract` locates phrases in each rationale by keyword matching (the first affirmative mention of each of ten waveform features, the stage label, and the first references to the preceding and subsequent epochs) and stores the attention from each phrase to the image tokens, averaged over the phrase tokens, the 36 decoder layers, and the attention heads. It runs on one GPU and supports models based on Qwen2.5-VL-3B.

`stats` tests whether a phrase attends more to the region it refers to than to a control, in 20 comparisons:

- for the ten features and the five stage labels, the share of attention on the relevant channels against the share on the same channels while phrases with other relevant channels are written;
- for K complexes, slow waves, and rapid eye movements, the share of attention inside the time window of the detected event against the share inside the window of a randomly paired phrase of the same recording;
- for references to an adjacent epoch, the share of attention on the referenced image against the share on that image while the other adjacent epoch is referenced.

Each comparison is a one-sided Wilcoxon signed-rank test on recording-level means with Holm correction and Cliff's delta, per test set and over all recordings. The output also holds the channel shares of every phrase and the attention curves around the detected events.

The temporal comparisons use waveform events detected in the filtered signals (`scripts/preprocess.py --save_signals`). `events` detects slow waves and rapid eye movements with [YASA](https://github.com/raphaelvallat/yasa) and K complexes with the [detector of Lechat et al.](https://github.com/Adelaide-Institute-for-Sleep-Health/K-complex_algorithm). Because the K-complex detector targets legacy Python dependencies, install it in a separate Conda environment following its upstream repository and pass that interpreter alongside the repository path.

```bash
python scripts/analyze_rationale.py attention events --datasets MASS-SS1 ABC DCSM \
    --kc_detector_python <detector environment>/bin/python --kc_detector_repo <path to K-complex_algorithm>
python scripts/analyze_rationale.py attention extract --predictions outputs/predictions/*.jsonl \
    --model_path outputs/sft/selected --attention_dir outputs/attention
python scripts/analyze_rationale.py attention stats --attention_dir outputs/attention \
    --output outputs/attention/statistics.json --table outputs/attention/table.csv
```

### Occlusion

Every epoch is staged under five conditions: unoccluded, with the three EEG channels, the two EOG channels, or chin EMG zeroed in all three images, and with all channels of both adjacent epochs zeroed. Zeroed channels are rendered as flat traces. `render` generates the occluded images from the stored filtered signals (`scripts/preprocess.py --save_signals`), and `generate` runs batch staging via vLLM.

`stats` compares every occluded output with the unoccluded output of the same epoch. The stage change rate is the share of epochs whose stage changes, by unoccluded stage; the mention withdrawal rate of a waveform feature is the share of epochs whose occluded rationale no longer affirms the feature, among the epochs whose unoccluded rationale affirms it. Twenty-one comparisons test whether occluding the channel group on which the rules define a stage or feature (EEG for N2, N3, alpha rhythm, K complexes, sleep spindles, and slow waves; EOG for R, eye blinks, rapid eye movements, and slow eye movements) has a larger effect than occluding each other group, and whether occluding the adjacent epochs changes N2 and R more often than W and N3. The tests are the same as for attention.

```bash
python scripts/analyze_rationale.py occlusion render --predictions outputs/predictions/*.jsonl \
    --occlusion_dir outputs/occlusion
python scripts/analyze_rationale.py occlusion generate --predictions outputs/predictions/*.jsonl \
    --occlusion_dir outputs/occlusion --model_path outputs/sft/selected --serve
python scripts/analyze_rationale.py occlusion stats --occlusion_dir outputs/occlusion \
    --output outputs/occlusion/statistics.json --table outputs/occlusion/table.csv
```

### Waveform readout

This step evaluates per-second spectral band-power and amplitude readouts from single-epoch images after WPT. A generated readout is counted as valid when it provides 30 per-second entries for all six channels with non-zero variance; valid readouts are compared against the signal-derived targets (`scripts/preprocess.py --wpt_targets`) using mean absolute error (MAE) and Pearson correlation. Running the same command on the unadapted base model provides the pre-WPT baseline.

```bash
python scripts/analyze_rationale.py wpt-readout generate --model_path outputs/wpt/merged --serve \
    --datasets MASS-SS1 --readouts outputs/readout/wpt.jsonl
python scripts/analyze_rationale.py wpt-readout generate --model_path models/Qwen2.5-VL-3B-Instruct --serve \
    --datasets MASS-SS1 --readouts outputs/readout/base.jsonl
python scripts/analyze_rationale.py wpt-readout stats --readouts outputs/readout/wpt.jsonl \
    --output outputs/readout/statistics.json
```

## Slurm templates

| Template | Purpose |
| :--- | :--- |
| `scripts/slurm/preprocess.sbatch` | Filter and render one dataset |
| `scripts/slurm/train.sbatch` | Multi-GPU LoRA training |
| `scripts/slurm/infer.sbatch` | Inference with a vLLM server started for the job |

Replace `<ACCOUNT>` and `<PARTITION>` with the values of your cluster and submit from the repository root.
