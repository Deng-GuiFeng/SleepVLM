"""Rule audit: a judge model decides whether rationales affirm the criteria of the ground-truth stage,
and mention rates are compared between correctly classified and misclassified epochs."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm import tqdm

from sleepvlm import STAGES
from sleepvlm.data.dataset import completed_keys, read_jsonl
from sleepvlm.evaluation.bootstrap import bootstrap_ci
from sleepvlm.evaluation.stats import add_holm_correction, average_across_test_sets, paired_comparison
from sleepvlm.prompts import load_prompt


@dataclass(frozen=True)
class Criterion:
    """A criterion of a stage-onset rule that rationales are audited against."""

    id: str
    stage: str
    rule: str
    wording: str


CRITERIA = (
    Criterion(
        "F1", "W", "W.1",
        "Alpha rhythm (i.e., posterior dominant rhythm) over the occipital region for >50% of the epoch",
    ),
    Criterion("F2", "W", "W.2", "0.5–2 Hz eye blinks for >50% of the epoch"),
    Criterion("F3", "N1", "N1.1", "Attenuation or replacement of alpha rhythm by LAMF activity"),
    Criterion("F4", "N1", "N1.2", "LAMF activity, or a 4–7 Hz background EEG"),
    Criterion("F5", "N1", "N1.2", "Vertex sharp waves, or slow eye movements (SEMs)"),
    Criterion("F6", "N2", "N2.1", "K complex unassociated with arousal"),
    Criterion("F7", "N2", "N2.1", "Sleep spindle of 11–16 Hz with duration ≥0.5 s"),
    Criterion(
        "F8", "N3", "N3.1",
        "High-amplitude slow wave activity (peak-to-peak >75 µV) for ≥20% of the epoch",
    ),
    Criterion("F9", "R", "R.1", "LAMF EEG activity without K complexes or sleep spindles"),
    Criterion("F10", "R", "R.1", "Low chin EMG tone"),
    Criterion("F11", "R", "R.1", "Rapid eye movements (REMs)"),
)
DECISIVE = ("yes", "no")
VERDICTS = (*DECISIVE, "ambiguous")

JUDGE_MODEL = "qwen3.6-plus"
JUDGE_PARAMETERS = {
    "temperature": 0,
    "max_tokens": 200,
    "response_format": {"type": "json_object"},
    "extra_body": {"enable_thinking": False},
}
API_KEY_VARIABLE = "DASHSCOPE_API_KEY"
BASE_URL_VARIABLE = "DASHSCOPE_BASE_URL"

N_RESAMPLES = 1000
SEED = 42
CORRECT, MISCLASSIFIED = 0, 1

TABLE_COLUMNS = (
    "id",
    "stage",
    "rule",
    "criterion",
    "mention_rate",
    "mention_rate_ci_low",
    "mention_rate_ci_high",
    "difference",
    "difference_ci_low",
    "difference_ci_high",
    "max_p_holm",
    "min_cliffs_delta",
)
_CELL_FORMATS = {
    "difference": "{:+.1f}",
    "difference_ci_low": "{:+.1f}",
    "difference_ci_high": "{:+.1f}",
    "max_p_holm": "{:.3g}",
    "min_cliffs_delta": "{:.3f}",
}


def stage_criteria(stage: str) -> list[Criterion]:
    """Return the criteria audited for epochs of a ground-truth stage."""
    return [criterion for criterion in CRITERIA if criterion.stage == stage]


def criterion_question(criterion: Criterion) -> str:
    """Render a criterion as a question; its wording starts in lower case unless it opens with an acronym."""
    wording = criterion.wording
    if not wording.split(" ", 1)[0].isupper():
        wording = wording[0].lower() + wording[1:]
    return f"Does the rationale affirmatively describe {wording}?"


def user_message(stage: str, rationale: str) -> str:
    """Build the user turn: the ground-truth stage, the rationale, and the questions of that stage."""
    criteria = stage_criteria(stage)
    instruction = (
        f"Please decide the following {len(criteria)} criteria "
        "(output exactly one JSON object whose keys are criterion IDs):"
    )
    lines = [
        f"Ground-truth sleep stage: {stage}",
        "",
        "Reasoning text (reasoning_text):",
        '"""',
        rationale.strip(),
        '"""',
        "",
        instruction,
    ]
    lines += [f"- {criterion.id}: {criterion_question(criterion)}" for criterion in criteria]
    return "\n".join(lines)


def build_request(record: dict, system_prompt: str) -> dict:
    """Return the chat-completion arguments that audit the rationale of one inference record."""
    return {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message(record["stage"], record["reasoning_text"])},
        ],
        **JUDGE_PARAMETERS,
    }


def is_eligible(record: dict) -> bool:
    """Return whether a record has a ground-truth stage among the five stages and a parsed rationale."""
    if record.get("stage") not in STAGES or record.get("parse_error"):
        return False
    return bool((record.get("reasoning_text") or "").strip())


def parse_verdicts(text: str, stage: str) -> dict[str, str]:
    """Parse a judge output into one verdict per criterion of `stage`.

    The JSON object may be wrapped in a fenced code block. A criterion that is missing
    or carries an unknown value counts as `ambiguous`; other keys are ignored. The
    result is empty when the text holds no JSON object.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        unfenced = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            data = json.loads(unfenced)
        except json.JSONDecodeError:
            return {}
    if not isinstance(data, dict):
        return {}
    verdicts = {}
    for criterion in stage_criteria(stage):
        value = data.get(criterion.id)
        value = value.lower().strip() if isinstance(value, str) else "ambiguous"
        verdicts[criterion.id] = value if value in VERDICTS else "ambiguous"
    return verdicts


def verdict_record(record: dict, judge_output: str) -> dict:
    """Combine an inference record with the judge output and its parsed verdicts."""
    return {
        "id": record["id"],
        "dataset": record["dataset"],
        "recording": record["recording"],
        "stage": record["stage"],
        "pred_stage": record.get("pred_stage"),
        "verdicts": parse_verdicts(judge_output, record["stage"]),
        "judge_output": judge_output,
    }


def create_client() -> Any:
    """Create an OpenAI-SDK client from `DASHSCOPE_API_KEY` and `DASHSCOPE_BASE_URL`."""
    from openai import OpenAI

    api_key = os.environ.get(API_KEY_VARIABLE)
    base_url = os.environ.get(BASE_URL_VARIABLE)
    if not api_key or not base_url:
        raise RuntimeError(f"Set the environment variables {API_KEY_VARIABLE} and {BASE_URL_VARIABLE}.")
    return OpenAI(api_key=api_key, base_url=base_url)


def retryable_errors() -> tuple[type[Exception], ...]:
    """Return the OpenAI-SDK rate-limit, timeout, and connection errors."""
    from openai import APIConnectionError, APITimeoutError, RateLimitError

    return RateLimitError, APITimeoutError, APIConnectionError


def request_with_retries(
    client: Any,
    request: dict,
    retry_on: tuple[type[Exception], ...],
    max_retries: int = 3,
) -> str:
    """Send one chat request and return the reply text.

    A request that raises one of `retry_on` is sent again up to `max_retries` times,
    waiting 1, 2, 4, ... seconds in between.
    """
    attempt = 0
    while True:
        try:
            response = client.chat.completions.create(**request)
            return response.choices[0].message.content or ""
        except retry_on:
            if attempt >= max_retries:
                raise
            time.sleep(2**attempt)
            attempt += 1


def judge(
    records: Iterable[dict],
    output: str | Path,
    num_workers: int = 64,
    max_retries: int = 3,
    limit: int | None = None,
    client: Any = None,
    retry_on: tuple[type[Exception], ...] | None = None,
) -> dict:
    """Audit the rationales of inference records with the judge model.

    Verdict records `{id, dataset, recording, stage, pred_stage, verdicts, judge_output}`
    are appended to `output`. Records already present in the file are skipped, so an
    interrupted run continues where it stopped. A request that fails writes nothing
    and is sent again by the next run.

    Args:
        records: Inference records; those without a ground-truth stage among the five
            stages or without a rationale are left out.
        output: JSON Lines file of the verdict records.
        num_workers: Number of concurrent requests.
        max_retries: Retries of a request after a rate-limit, timeout, or connection error.
        limit: Send at most this many requests.
        client: OpenAI-SDK client; created with `create_client` when omitted.
        retry_on: Exceptions that trigger a retry; `retryable_errors()` when omitted.

    Returns:
        Counts of `eligible`, `skipped` (already judged), `judged`, and `failed`
        records, and `last_error`, the message of the most recent failure or `None`.
    """
    output = Path(output)
    done = completed_keys(output, ("dataset", "id"))
    eligible = [record for record in records if is_eligible(record)]
    pending = [record for record in eligible if (record["dataset"], record["id"]) not in done]
    summary = {
        "eligible": len(eligible),
        "skipped": len(eligible) - len(pending),
        "judged": 0,
        "failed": 0,
        "last_error": None,
    }
    pending = pending[:limit] if limit else pending
    if not pending:
        return summary

    client = create_client() if client is None else client
    retry_on = retryable_errors() if retry_on is None else retry_on
    system_prompt = load_prompt("rule_audit")

    def audit(record: dict) -> str:
        return request_with_retries(client, build_request(record, system_prompt), retry_on, max_retries)

    queue = iter(pending)
    running: dict[Future, dict] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(output, "a", encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=num_workers) as pool,
        tqdm(total=len(pending), desc="Rule audit") as progress,
    ):
        while True:
            for record in itertools.islice(queue, 2 * num_workers - len(running)):
                running[pool.submit(audit, record)] = record
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                record = running.pop(future)
                error = future.exception()
                if error is None:
                    line = json.dumps(verdict_record(record, future.result()), ensure_ascii=False)
                    handle.write(line + "\n")
                    summary["judged"] += 1
                else:
                    summary["failed"] += 1
                    summary["last_error"] = f"{type(error).__name__}: {error}"
            handle.flush()
            progress.update(len(finished))
    return summary


def _decisive_counts(records: Iterable[dict]) -> dict[str, dict[str, np.ndarray]]:
    """Count decisive verdicts per criterion and recording.

    Each recording holds a 2 x 2 array: rows are correctly classified and misclassified
    epochs, columns the numbers of `yes` verdicts and of decisive (`yes` or `no`) verdicts.
    Only the criteria of a record's ground-truth stage are counted.
    """
    counts: dict[str, dict[str, np.ndarray]] = {criterion.id: {} for criterion in CRITERIA}
    for record in records:
        group = CORRECT if record.get("pred_stage") == record["stage"] else MISCLASSIFIED
        for criterion in stage_criteria(record["stage"]):
            verdict = record["verdicts"].get(criterion.id)
            if verdict not in DECISIVE:
                continue
            table = counts[criterion.id].setdefault(record["recording"], np.zeros((2, 2), dtype=np.int64))
            table[group] += (verdict == "yes", 1)
    return counts


def _ratio(totals: np.ndarray) -> dict[str, float]:
    return {"ratio": float(totals[0] / totals[1])}


def _compare_groups(by_recording: dict[str, np.ndarray], n_resamples: int, seed: int) -> dict:
    """Compare the recording-level mention rates of correctly classified and misclassified epochs."""
    paired = sorted(recording for recording, table in by_recording.items() if table[:, 1].all())
    rates = np.array([by_recording[recording][:, 0] / by_recording[recording][:, 1] for recording in paired])
    rates = rates.reshape(-1, 2)
    comparison = paired_comparison(rates[:, CORRECT], rates[:, MISCLASSIFIED])
    if "difference" in comparison:
        differences = rates[:, CORRECT] - rates[:, MISCLASSIFIED]
        n_paired = len(differences)
        rng = np.random.RandomState(seed)
        means = [differences[rng.randint(0, n_paired, size=n_paired)].mean() for _ in range(n_resamples)]
        low, high = np.percentile(means, [2.5, 97.5])
        comparison["ci95"] = (float(low), float(high))
    return comparison


def criterion_statistics(records: Iterable[dict], n_resamples: int = N_RESAMPLES, seed: int = SEED) -> dict:
    """Mention rates and correct-versus-misclassified comparisons of the criteria in one test set.

    For every criterion with decisive verdicts the result holds:

    - `mention_rate`: `n_yes / n_decisive` over the pooled epochs, with `ci95` from
      resampling the `n_recordings` recordings that contribute decisive verdicts;
    - `comparison`: the one-sided paired comparison of the recording-level mention rates
      of correctly classified (`target`) and misclassified (`control`) epochs over the
      recordings with decisive verdicts in both groups, with `ci95` of the mean paired
      `difference` and the Holm-corrected `p_holm` across criteria.
    """
    statistics = {}
    for criterion_id, by_recording in _decisive_counts(records).items():
        if not by_recording:
            continue
        pooled = {recording: table.sum(axis=0) for recording, table in by_recording.items()}
        n_yes, n_decisive = np.sum(list(pooled.values()), axis=0)
        statistics[criterion_id] = {
            "n_recordings": len(pooled),
            "n_yes": int(n_yes),
            "n_decisive": int(n_decisive),
            "mention_rate": float(n_yes / n_decisive),
            "ci95": bootstrap_ci(pooled, _ratio, n_resamples=n_resamples, seed=seed)["ratio"],
            "comparison": _compare_groups(by_recording, n_resamples, seed),
        }
    add_holm_correction({criterion_id: entry["comparison"] for criterion_id, entry in statistics.items()})
    return statistics


def average_statistics(test_sets: dict[str, dict]) -> dict:
    """Average the statistics of every criterion across test sets.

    Mention rates and differences are unweighted means of the per-test-set estimates
    with propagated confidence intervals. Each comparison also reports the largest
    Holm-corrected p-value and the smallest Cliff's delta among the test sets.
    """
    averages = {}
    for criterion in CRITERIA:
        entries = [test_set[criterion.id] for test_set in test_sets.values() if criterion.id in test_set]
        if not entries:
            continue
        estimates = [(entry["mention_rate"], *entry["ci95"]) for entry in entries]
        rate, low, high = average_across_test_sets(estimates, bounds=(0.0, 1.0))
        average = {"n_test_sets": len(entries), "mention_rate": rate, "ci95": (low, high)}
        comparisons = [entry["comparison"] for entry in entries if "difference" in entry["comparison"]]
        if comparisons:
            estimates = [(comparison["difference"], *comparison["ci95"]) for comparison in comparisons]
            difference, low, high = average_across_test_sets(estimates, bounds=(-1.0, 1.0))
            average["comparison"] = {
                "n_test_sets": len(comparisons),
                "difference": difference,
                "ci95": (low, high),
                "max_p_holm": max(comparison["p_holm"] for comparison in comparisons),
                "min_cliffs_delta": min(comparison["cliffs_delta"] for comparison in comparisons),
            }
        averages[criterion.id] = average
    return averages


def audit_statistics(
    verdict_records: Iterable[dict],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Compute the rule-audit statistics of every test set and their averages.

    Args:
        verdict_records: Records `{id, dataset, recording, stage, pred_stage, verdicts}`;
            `dataset` names the test set.
        n_resamples: Number of recording-level bootstrap resamples.
        seed: Seed of the bootstrap.

    Returns:
        `{"test_sets": {name: criterion_statistics}, "average": average_statistics}`.
    """
    by_test_set: dict[str, list[dict]] = {}
    for record in verdict_records:
        by_test_set.setdefault(record["dataset"], []).append(record)
    test_sets = {
        name: criterion_statistics(records, n_resamples=n_resamples, seed=seed)
        for name, records in by_test_set.items()
    }
    return {"test_sets": test_sets, "average": average_statistics(test_sets)}


def table_rows(average: dict) -> list[dict]:
    """Return one table row per criterion from the averaged statistics.

    Mention rates are in percent and differences (correctly classified minus
    misclassified) in percentage points. The comparison columns are `None` when no
    test set has enough paired recordings.
    """
    rows = []
    for criterion in CRITERIA:
        entry = average.get(criterion.id)
        if entry is None:
            continue
        comparison = entry.get("comparison")
        row = {
            "id": criterion.id,
            "stage": criterion.stage,
            "rule": criterion.rule,
            "criterion": criterion.wording,
            "mention_rate": 100 * entry["mention_rate"],
            "mention_rate_ci_low": 100 * entry["ci95"][0],
            "mention_rate_ci_high": 100 * entry["ci95"][1],
            "difference": 100 * comparison["difference"] if comparison else None,
            "difference_ci_low": 100 * comparison["ci95"][0] if comparison else None,
            "difference_ci_high": 100 * comparison["ci95"][1] if comparison else None,
            "max_p_holm": comparison["max_p_holm"] if comparison else None,
            "min_cliffs_delta": comparison["min_cliffs_delta"] if comparison else None,
        }
        rows.append(row)
    return rows


def _format_cell(column: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _CELL_FORMATS.get(column, "{:.1f}").format(value)


def write_table(path: str | Path, rows: list[dict]) -> None:
    """Write table rows to a CSV file with percentages rounded to one decimal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(TABLE_COLUMNS)
        for row in rows:
            writer.writerow([_format_cell(column, row[column]) for column in TABLE_COLUMNS])


def _print_table(rows: list[dict]) -> None:
    widths = (5, 7, 6, 20, 24, 10, 0)
    header = ("ID", "Stage", "Rule", "Mention rate (%)", "Difference (pp)", "Max p", "Min delta")
    print("".join(f"{name:<{width}}" for name, width in zip(header, widths)))
    for row in rows:
        cell = {column: _format_cell(column, row[column]) for column in TABLE_COLUMNS}
        rate = f"{cell['mention_rate']} [{cell['mention_rate_ci_low']}, {cell['mention_rate_ci_high']}]"
        difference = ""
        if row["difference"] is not None:
            difference = f"{cell['difference']} [{cell['difference_ci_low']}, {cell['difference_ci_high']}]"
        values = (cell["id"], cell["stage"], cell["rule"], rate, difference)
        values += (cell["max_p_holm"], cell["min_cliffs_delta"])
        print("".join(f"{value:<{width}}" for value, width in zip(values, widths)))


def _run(args: argparse.Namespace) -> None:
    if args.step == "judge":
        if not args.predictions:
            raise SystemExit("The judge step requires --predictions.")
        records = [record for path in args.predictions for record in read_jsonl(path)]
        summary = judge(
            records,
            args.verdicts,
            num_workers=args.num_workers,
            max_retries=args.max_retries,
            limit=args.limit,
        )
        print(
            f"Judged {summary['judged']} of {summary['eligible']} rationales "
            f"({summary['skipped']} already in {args.verdicts}, {summary['failed']} failed)"
        )
        if summary["failed"]:
            print(f"Last error: {summary['last_error']}")
            print("Run the judge step again to repeat the failed requests.")
        return

    results = audit_statistics(read_jsonl(args.verdicts), n_resamples=args.n_resamples, seed=args.seed)
    rows = table_rows(results["average"])
    print(f"Averages across {len(results['test_sets'])} test set(s): {', '.join(results['test_sets'])}")
    _print_table(rows)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.table:
        write_table(args.table, rows)


def register(subparsers, config: dict) -> None:
    """Add the `rule-audit` sub-command."""
    parser = subparsers.add_parser(
        "rule-audit", help="audit of the rationales against the criteria of the ground-truth stage"
    )
    parser.add_argument("step", choices=["judge", "stats"],
                        help="judge: query the judge model; stats: compute the statistics from its verdicts")
    parser.add_argument("--verdicts", required=True, help="JSON Lines file with the verdicts of the judge")
    parser.add_argument("--predictions", nargs="+",
                        help="prediction files from scripts/infer.py (judge)")
    parser.add_argument("--num_workers", type=int, default=config.get("num_workers", 64),
                        help="concurrent requests")
    parser.add_argument("--max_retries", type=int, default=config.get("max_retries", 3),
                        help="retries after a rate-limit, timeout, or connection error")
    parser.add_argument("--limit", type=int, help="send at most this many requests")
    parser.add_argument("--n_resamples", type=int, default=config.get("n_resamples", N_RESAMPLES),
                        help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=config.get("seed", SEED), help="seed of the bootstrap")
    parser.add_argument("--output", help="JSON file for the statistics")
    parser.add_argument("--table", help="CSV file for the table of averages across test sets")
    parser.set_defaults(run=_run)
