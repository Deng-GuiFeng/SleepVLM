#!/usr/bin/env python
r"""Select the SFT checkpoint with the highest validation kappa.

Every `checkpoint-<step>` adapter in `--run_dir` is merged into `--base_model`
(the merged WPT model the adapters were trained on), staged on the validation
subjects, and scored with Cohen's kappa over the pooled validation epochs. The
best merged model is kept as `<run_dir>/selected`.

Examples:
    # vLLM backend: one server is started per checkpoint
    python scripts/select_checkpoint.py --run_dir outputs/sft --base_model outputs/wpt/merged \
        --images data/MASS-SS3/images

    # vLLM installed in a separate environment
    python scripts/select_checkpoint.py --run_dir outputs/sft --base_model outputs/wpt/merged \
        --images data/MASS-SS3/images --vllm_launcher "conda run --no-capture-output -n vllm"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sleepvlm.data.dataset import iter_windows, window_record
from sleepvlm.evaluation.checkpoint_selector import select_checkpoint
from sleepvlm.prompts import load_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="training output directory with checkpoint-<step> adapters")
    parser.add_argument("--base_model", required=True, help="model the adapters were trained on")
    parser.add_argument("--images", required=True, help="image directory of the validation recordings")
    parser.add_argument("--split", default="configs/splits/mass_ex.json", help="subject split file")
    parser.add_argument("--subset", default="val_subjects", help="key of the split file with the validation subjects")
    parser.add_argument("--prompt", default="sft_fine", help="name of the staging prompt")
    parser.add_argument("--backend", default="vllm", choices=["vllm", "hf"], help="inference backend")
    parser.add_argument("--vllm_launcher", default="", help="command prefix that makes `vllm` available")
    parser.add_argument("--port", type=int, default=8000, help="port of the vLLM server")
    parser.add_argument("--num_workers", type=int, default=64, help="concurrent requests (vLLM backend)")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size (Transformers backend)")
    parser.add_argument("--limit", type=int, help="use at most this many validation epochs")
    args = parser.parse_args()

    recordings = json.loads(Path(args.split).read_text(encoding="utf-8"))[args.subset]
    dataset = Path(args.images).resolve().parent.name
    windows = [window_record(window) for window in iter_windows(args.images, dataset, recordings)]
    if args.limit:
        windows = windows[: args.limit]
    system_prompt = load_prompt(args.prompt)

    def stage_validation_set(model_dir: Path) -> list[dict]:
        if args.backend == "hf":
            from sleepvlm.inference.hf_infer import HFGenerator

            return HFGenerator(model_dir).stage_windows(windows, system_prompt, batch_size=args.batch_size)
        from sleepvlm.inference.vllm_client import VLLMClient, VLLMServer

        log_path = Path(args.run_dir) / f"vllm-{model_dir.name}.log"
        with VLLMServer(model_dir, port=args.port, launcher=args.vllm_launcher, log_path=log_path) as server:
            client = VLLMClient(server.api_base, model_dir)
            return client.stage_windows(windows, system_prompt, num_workers=args.num_workers)

    result = select_checkpoint(args.run_dir, args.base_model, stage_validation_set)
    print(f"Selected checkpoint-{result['selected']} -> {Path(args.run_dir) / 'selected'}")


if __name__ == "__main__":
    main()
