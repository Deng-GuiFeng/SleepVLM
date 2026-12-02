# Data

SleepVLM operates on six AASM-recommended PSG channels: three EEG derivations (F4, C4, O2), two EOG channels (LOC, ROC), and chin EMG. This guide documents dataset access, raw and preprocessed directory layouts, and custom EDF ingestion.

## Datasets

| Dataset | Recordings | Role | Access |
| :--- | :---: | :--- | :--- |
| MASS-SS2, MASS-SS4, MASS-SS5 | 19 + 40 + 26 | Unannotated data for waveform-perceptual pre-training | [MASS](https://borealisdata.ca/dataverse/MASS) (data use agreement) |
| MASS-SS3 with [MASS-EX](https://github.com/Deng-GuiFeng/MASS-EX) | 62 | Supervised fine-tuning (50 training, 12 validation subjects) | MASS; annotations in the `MASS-EX/` submodule |
| MASS-SS1 | 53 | Held-out test set | MASS |
| ZUAMHCS | 100 | External test set | Zhejiang University Affiliated Mental Health Center Sleep clinical cohort (restricted under institutional IRB) |
| ABC | 132 | External test set | [NSRR](https://sleepdata.org/datasets/abc) (data use agreement) |
| DCSM | 255 | External test set | [ERDA](https://erda.ku.dk/public/archives/db553715ecbe1f3ac66c1dc569826eef/published-archive.html) |

MASS-EX provides the sleep stage and the applicable rule identifiers for every scored epoch of MASS-SS3 except the first and last epoch of each recording; for five subjects it also provides an expert-annotated rationale. `configs/splits/mass_ex.json` lists the subjects with fine-grained annotations, coarse annotations, the validation subjects, and the MASS-SS1 test recordings.

## Raw data layout

```
data/raw/
├── MASS/
│   ├── SS1/    01-01-0001 PSG.edf, 01-01-0001 Base.edf, ...
│   ├── SS2/    01-02-0001 PSG.edf, ...
│   ├── SS3/    01-03-0001 PSG.edf, 01-03-0001 Base.edf, ...
│   ├── SS4/    01-04-0001 PSG.edf, ...
│   └── SS5/    01-05-0001 PSG.edf, ...
├── ABC/        polysomnography/edfs/<visit>/<id>.edf
│               polysomnography/annotations-events-profusion/<visit>/<id>-profusion.xml
└── DCSM/       <id>/psg.edf, <id>/hypnogram.ids
```

## Preprocessing

`scripts/preprocess.py` applies the same processing to every dataset:

1. EEG and EOG are band-pass filtered at 0.3–35 Hz and chin EMG at 10–100 Hz (capped below the Nyquist frequency of the recording) with fourth-order zero-phase Butterworth filters, followed by a 50 Hz notch filter (Q = 20).
2. Signals are resampled to 100 Hz and segmented into non-overlapping 30-s epochs.
3. Each epoch is rendered as a 448 × 224 image on a black background with six stacked channel bands (top to bottom: F4, C4, O2, LOC, ROC, chin EMG), fixed amplitude scales (±50 µV for EEG and EOG, ±40 µV for chin EMG), and 1-s and 5-s grid lines.

```bash
# Annotated MASS subsets (SS1, SS3)
python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/SS1 --output_dir data/MASS-SS1 \
    --save_signals --wpt_targets
python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/SS3 --output_dir data/MASS-SS3

# MASS subsets used as unannotated data (SS2, SS4, SS5)
for subset in SS2 SS4 SS5; do
    python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/$subset \
        --output_dir data/MASS-$subset --unannotated --wpt_targets
done

# External test sets
python scripts/preprocess.py --loader abc --input_dir data/raw/ABC --output_dir data/ABC --save_signals
python scripts/preprocess.py --loader dcsm --input_dir data/raw/DCSM --output_dir data/DCSM --save_signals
```

| Option | Output |
| :--- | :--- |
| (always) | `images/<recording>/<epoch>_<stage>.png`, or `<epoch>.png` for unannotated recordings |
| `--wpt_targets` | `wpt_targets/<recording>.npz`: per-second delta, theta, alpha, and beta band powers (dB) and mean absolute values (µV), used for pre-training and by the waveform readout analysis |
| `--save_signals` | `signals/<recording>.npz`: filtered signals at 100 Hz, used by the attention and occlusion analyses |

Dataset-specific handling:

- **MASS** (annotated): the scored segments of a recording are concatenated and their epochs numbered consecutively; the epoch indices of MASS-EX refer to this numbering. EEG uses the CLE or LER reference of the recording, and chin EMG is the difference of the two chin electrodes when both are available.
- **ABC**: recordings are trimmed to the sleep period plus 30 epochs of wakefulness on each side.
- **DCSM**: wake periods longer than 60 epochs at the beginning or end of a recording, or longer than 120 epochs within it, are shortened to 60 epochs on each side, and the remaining epochs are numbered consecutively.

Unscored epochs are saved as `<epoch>_U.png`; they are retained as preceding or subsequent temporal context but excluded as target epochs during staging and evaluation.

## Custom EDF recordings

The `custom` loader reads EDF files from one directory:

```
my_recordings/
├── night1.edf
├── night1.csv        optional: one stage label (W, N1, N2, N3, R) per 30-s epoch, one per line
└── channels.json     optional: EDF labels of the six channels
```

`channels.json` maps each channel to a list of EDF labels tried in order; a two-element list denotes a derivation computed as the difference of two labels. Without the file, the following map is used:

```json
{
  "F4": ["F4-M1", ["F4", "M1"]],
  "C4": ["C4-M1", ["C4", "M1"]],
  "O2": ["O2-M1", ["O2", "M1"]],
  "LOC": ["E1-M2", ["E1", "M2"]],
  "ROC": ["E2-M2", ["E2", "M2"], "E2-M1", ["E2", "M1"]],
  "Chin": ["Chin1-Chin2", ["Chin1", "Chin2"], "Chin"]
}
```

```bash
python scripts/preprocess.py --loader custom --input_dir my_recordings --output_dir data/my_recordings
python scripts/infer.py --backend hf --model_path models/SleepVLM-3B \
    --images data/my_recordings/images --output outputs/predictions/my_recordings.jsonl
```

The EDF header must declare the physical unit of each channel so that the signals are read in microvolts. Recordings without a hypnogram file are processed as unannotated, and every epoch except the first and the last is staged.

## Training files

```bash
python scripts/prepare_data.py --stage wpt --datasets MASS-SS2 MASS-SS4 MASS-SS5 --output_dir data/wpt
python scripts/prepare_data.py --stage sft --output_dir data/sft
```

- **WPT**: one sample per epoch image; the target is the per-second readout of the visible channels.
- **SFT**: one sample per annotated epoch of the training subjects, with the preceding and subsequent epoch images as context. Samples from fine-grained annotations supervise the rationale, rule identifiers, and stage; samples from coarse annotations supervise the rule identifiers and stage. The first and last epochs of a recording are used as context only.

`--tracks fine` restricts SFT to the subjects with fine-grained annotations, and `--no-rules` omits the scoring rules from the prompt and the rule identifiers from the targets.
