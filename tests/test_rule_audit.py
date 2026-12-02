"""Tests of the rule audit: criteria, judge requests, verdict parsing, and statistics."""

from __future__ import annotations

import argparse
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from sleepvlm import STAGES
from sleepvlm.analysis import rule_audit
from sleepvlm.analysis.rule_audit import (
    CRITERIA,
    TABLE_COLUMNS,
    audit_statistics,
    average_statistics,
    build_request,
    criterion_question,
    criterion_statistics,
    is_eligible,
    judge,
    parse_verdicts,
    register,
    request_with_retries,
    stage_criteria,
    table_rows,
    user_message,
    write_table,
)
from sleepvlm.prompts import load_prompt

BY_ID = {criterion.id: criterion for criterion in CRITERIA}

# Decisive verdicts per recording as (yes, no) counts of correctly classified and of misclassified epochs.
F8_COUNTS = {
    "r1": ((3, 1), (1, 3)),
    "r2": ((2, 2), (1, 3)),
    "r3": ((4, 0), (1, 3)),
    "r4": ((4, 1), (1, 4)),
    "r5": ((3, 2), (1, 4)),
    "r6": ((1, 1), (2, 3)),
    "r7": ((2, 0), (0, 0)),
}
F6_COUNTS = {
    "r1": ((2, 3), (1, 1)),
    "r2": ((1, 4), (2, 3)),
    "r3": ((4, 1), (1, 1)),
    "r4": ((3, 2), (1, 4)),
    "r5": ((1, 0), (1, 1)),
    "r6": ((4, 1), (1, 4)),
}
F7_COUNTS = {name: ((1, 0), (0, 1)) for name in ("r1", "r2", "r3")}


def verdict_records(dataset: str, criterion_id: str, counts: dict) -> list[dict]:
    """Build verdict records; every recording also gets one ambiguous verdict per group."""
    stage = BY_ID[criterion_id].stage
    records = []
    for recording, groups in counts.items():
        for is_correct, (n_yes, n_no) in zip((True, False), groups):
            for verdict in ["yes"] * n_yes + ["no"] * n_no + ["ambiguous"]:
                verdicts = {criterion.id: "ambiguous" for criterion in stage_criteria(stage)}
                verdicts[criterion_id] = verdict
                records.append({
                    "id": f"{recording}#{len(records)}",
                    "dataset": dataset,
                    "recording": recording,
                    "stage": stage,
                    "pred_stage": stage if is_correct else "N1",
                    "verdicts": verdicts,
                })
    return records


def make_test_set(dataset: str) -> list[dict]:
    return (
        verdict_records(dataset, "F8", F8_COUNTS)
        + verdict_records(dataset, "F6", F6_COUNTS)
        + verdict_records(dataset, "F7", F7_COUNTS)
    )


def bootstrap_interval(rows: dict[str, list[float]], statistic) -> tuple[float, float]:
    """Percentile interval from 1,000 resamples of the recordings in sorted order."""
    stacked = np.array([rows[name] for name in sorted(rows)], dtype=float)
    rng = np.random.RandomState(42)
    draws = [statistic(stacked[rng.randint(0, len(stacked), size=len(stacked))]) for _ in range(1000)]
    return tuple(np.percentile(draws, [2.5, 97.5]))


def inference_record(epoch: int, stage: str, rationale: str | None) -> dict:
    return {
        "id": f"rec#{epoch}",
        "dataset": "DS",
        "recording": "rec",
        "epoch": epoch,
        "stage": stage,
        "images": [],
        "output": "",
        "pred_stage": stage if rationale else None,
        "applicable_rules": [],
        "reasoning_text": rationale,
        "parse_error": None if rationale else "no JSON object found",
    }


def fake_client(reply):
    """Client whose chat completion returns `reply(request)` as the message content."""

    def create(**request):
        message = SimpleNamespace(content=reply(request))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_criteria():
    assert [criterion.id for criterion in CRITERIA] == [f"F{index}" for index in range(1, 12)]
    assert [len(stage_criteria(stage)) for stage in STAGES] == [2, 3, 2, 1, 3]
    assert [criterion.rule for criterion in CRITERIA] == [
        "W.1", "W.2", "N1.1", "N1.2", "N1.2", "N2.1", "N2.1", "N3.1", "R.1", "R.1", "R.1",
    ]
    assert all(criterion.rule.startswith(criterion.stage) for criterion in CRITERIA)


def test_criterion_question():
    assert criterion_question(BY_ID["F1"]) == (
        "Does the rationale affirmatively describe alpha rhythm (i.e., posterior dominant rhythm) "
        "over the occipital region for >50% of the epoch?"
    )
    assert criterion_question(BY_ID["F2"]) == (
        "Does the rationale affirmatively describe 0.5–2 Hz eye blinks for >50% of the epoch?"
    )
    assert criterion_question(BY_ID["F4"]) == (
        "Does the rationale affirmatively describe LAMF activity, or a 4–7 Hz background EEG?"
    )
    assert criterion_question(BY_ID["F6"]) == (
        "Does the rationale affirmatively describe K complex unassociated with arousal?"
    )
    prefix = "Does the rationale affirmatively describe "
    assert criterion_question(BY_ID["F8"]).startswith(prefix + "high-amplitude slow wave activity ")
    assert criterion_question(BY_ID["F9"]).startswith(prefix + "LAMF EEG activity ")
    assert criterion_question(BY_ID["F10"]) == "Does the rationale affirmatively describe low chin EMG tone?"


def test_user_message():
    assert user_message("N3", "  Slow waves fill the epoch.\n") == "\n".join([
        "Ground-truth sleep stage: N3",
        "",
        "Reasoning text (reasoning_text):",
        '"""',
        "Slow waves fill the epoch.",
        '"""',
        "",
        "Please decide the following 1 criteria "
        "(output exactly one JSON object whose keys are criterion IDs):",
        "- F8: Does the rationale affirmatively describe high-amplitude slow wave activity "
        "(peak-to-peak >75 µV) for ≥20% of the epoch?",
    ])
    for stage in STAGES:
        lines = user_message(stage, "text").splitlines()
        listed = [line.split(":")[0] for line in lines if line.startswith("- ")]
        assert listed == [f"- {criterion.id}" for criterion in stage_criteria(stage)]
        assert f"following {len(listed)} criteria" in lines[-len(listed) - 1]


def test_build_request():
    system_prompt = load_prompt("rule_audit")
    request = build_request(inference_record(3, "R", "Low chin tone with REMs."), system_prompt)
    assert request["model"] == "qwen3.6-plus"
    assert request["temperature"] == 0
    assert request["max_tokens"] == 200
    assert request["response_format"] == {"type": "json_object"}
    assert request["extra_body"] == {"enable_thinking": False}
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert request["messages"][0]["content"] == system_prompt
    assert request["messages"][1]["content"].count("\n- F") == 3


def test_is_eligible():
    assert is_eligible(inference_record(1, "N2", "A K complex is visible."))
    assert not is_eligible(inference_record(1, "U", "A K complex is visible."))
    assert not is_eligible(inference_record(1, "N2", None))
    assert not is_eligible(inference_record(1, "N2", "  "))
    unparsed = inference_record(1, "N2", "A K complex is visible.")
    unparsed["parse_error"] = "invalid sleep_stage: 'N4'"
    assert not is_eligible(unparsed)


def test_parse_verdicts():
    assert parse_verdicts('{"F6": "yes", "F7": "no"}', "N2") == {"F6": "yes", "F7": "no"}
    assert parse_verdicts('```json\n{"F8": " YES"}\n```', "N3") == {"F8": "yes"}
    assert parse_verdicts('{"F9": "maybe", "F10": 1, "F1": "yes"}', "R") == {
        "F9": "ambiguous",
        "F10": "ambiguous",
        "F11": "ambiguous",
    }
    assert parse_verdicts("The rationale mentions a spindle.", "N2") == {}
    assert parse_verdicts('["yes"]', "N2") == {}


def test_request_with_retries(monkeypatch):
    delays = []
    monkeypatch.setattr(rule_audit.time, "sleep", delays.append)
    outcomes = iter([TimeoutError(), TimeoutError(), "done"])

    def reply(request):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert request_with_retries(fake_client(reply), {}, (TimeoutError,), max_retries=3) == "done"
    assert delays == [1, 2]


def test_request_with_retries_gives_up(monkeypatch):
    delays = []
    monkeypatch.setattr(rule_audit.time, "sleep", delays.append)

    def reply(request):
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        request_with_retries(fake_client(reply), {}, (TimeoutError,), max_retries=3)
    assert delays == [1, 2, 4]

    def reject(request):
        raise ValueError("rejected")

    with pytest.raises(ValueError):
        request_with_retries(fake_client(reject), {}, (TimeoutError,), max_retries=3)
    assert delays == [1, 2, 4]


def test_judge_appends_and_resumes(tmp_path):
    records = [
        inference_record(1, "N3", "High-amplitude slow waves cover half of the epoch."),
        inference_record(2, "W", "No alpha rhythm is visible."),
        inference_record(3, "U", "Alpha rhythm dominates."),
        inference_record(4, "R", None),
        inference_record(5, "N2", "A sleep spindle is present."),
    ]
    output = tmp_path / "audit" / "verdicts.jsonl"
    requests = []

    def reply(request):
        requests.append(request)
        user = request["messages"][1]["content"]
        if user.startswith("Ground-truth sleep stage: N2"):
            raise ValueError("rejected")
        if user.startswith("Ground-truth sleep stage: N3"):
            return '{"F8": "yes"}'
        return '```json\n{"F1": "no"}\n```'

    summary = judge(records, output, num_workers=2, client=fake_client(reply), retry_on=(TimeoutError,))
    assert summary == {
        "eligible": 3,
        "skipped": 0,
        "judged": 2,
        "failed": 1,
        "last_error": "ValueError: rejected",
    }
    assert len(requests) == 3
    assert all(request["messages"][0]["content"] == load_prompt("rule_audit") for request in requests)

    lines = output.read_text(encoding="utf-8").splitlines()
    written = {record["id"]: record for record in map(json.loads, lines)}
    assert written == {
        "rec#1": {
            "id": "rec#1",
            "dataset": "DS",
            "recording": "rec",
            "stage": "N3",
            "pred_stage": "N3",
            "verdicts": {"F8": "yes"},
            "judge_output": '{"F8": "yes"}',
        },
        "rec#2": {
            "id": "rec#2",
            "dataset": "DS",
            "recording": "rec",
            "stage": "W",
            "pred_stage": "W",
            "verdicts": {"F1": "no", "F2": "ambiguous"},
            "judge_output": '```json\n{"F1": "no"}\n```',
        },
    }

    requests.clear()
    client = fake_client(lambda request: requests.append(request) or '{"F6": "no", "F7": "yes"}')
    summary = judge(records, output, client=client, retry_on=(TimeoutError,))
    assert summary == {"eligible": 3, "skipped": 2, "judged": 1, "failed": 0, "last_error": None}
    assert len(requests) == 1
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[-1])["verdicts"] == {"F6": "no", "F7": "yes"}

    summary = judge(records, output, client=client, retry_on=(TimeoutError,))
    assert (summary["skipped"], summary["judged"]) == (3, 0)


def test_judge_limit(tmp_path):
    records = [inference_record(epoch, "N3", "Slow waves.") for epoch in range(1, 6)]
    output = tmp_path / "verdicts.jsonl"
    client = fake_client(lambda request: '{"F8": "no"}')
    summary = judge(records, output, limit=2, client=client, retry_on=(TimeoutError,))
    assert (summary["eligible"], summary["judged"]) == (5, 2)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2


def test_judge_sends_every_pending_request_once(tmp_path):
    records = [inference_record(epoch, "N3", f"Slow waves in epoch {epoch}.") for epoch in range(1, 41)]
    records += [{**record, "dataset": "Other"} for record in records[:5]]
    output = tmp_path / "verdicts.jsonl"
    requests = []
    client = fake_client(lambda request: requests.append(request) or '{"F8": "yes"}')

    summary = judge(records, output, num_workers=3, client=client, retry_on=(TimeoutError,))
    assert (summary["eligible"], summary["skipped"], summary["judged"], summary["failed"]) == (45, 0, 45, 0)
    assert len(requests) == 45
    written = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert sorted((record["dataset"], record["id"]) for record in written) == sorted(
        (record["dataset"], record["id"]) for record in records
    )

    summary = judge(records, output, num_workers=3, client=client, retry_on=(TimeoutError,))
    assert (summary["skipped"], summary["judged"]) == (45, 0)
    assert len(requests) == 45


def test_mention_rates():
    statistics = criterion_statistics(make_test_set("A"))
    assert set(statistics) == {"F6", "F7", "F8"}

    f8 = statistics["F8"]
    assert (f8["n_yes"], f8["n_decisive"], f8["n_recordings"]) == (26, 53, 7)
    assert f8["mention_rate"] == pytest.approx(26 / 53)
    totals = {name: [c[0] + m[0], sum(c) + sum(m)] for name, (c, m) in F8_COUNTS.items()}
    expected = bootstrap_interval(totals, lambda rows: rows[:, 0].sum() / rows[:, 1].sum())
    assert f8["ci95"] == pytest.approx(expected)
    assert f8["ci95"][0] < f8["mention_rate"] < f8["ci95"][1]

    assert statistics["F6"]["mention_rate"] == pytest.approx(22 / 47)
    f7 = statistics["F7"]
    assert (f7["n_yes"], f7["n_decisive"], f7["n_recordings"]) == (3, 6, 3)
    assert f7["mention_rate"] == pytest.approx(0.5)


def test_correct_versus_misclassified():
    statistics = criterion_statistics(make_test_set("A"))

    # F8: six paired recordings with differences 0.5, 0.25, 0.75, 0.6, 0.4, 0.1, all positive.
    f8 = statistics["F8"]["comparison"]
    assert f8["n_recordings"] == 6
    assert f8["target"] == pytest.approx(4.15 / 6)
    assert f8["control"] == pytest.approx(1.55 / 6)
    assert f8["difference"] == pytest.approx(2.6 / 6)
    assert f8["p_value"] == pytest.approx(1 / 64)
    assert f8["cliffs_delta"] == pytest.approx(1.0)
    differences = {"r1": [0.5], "r2": [0.25], "r3": [0.75], "r4": [0.6], "r5": [0.4], "r6": [0.1]}
    assert f8["ci95"] == pytest.approx(bootstrap_interval(differences, lambda rows: rows.mean()))

    # F6: differences -0.1, -0.2, 0.3, 0.4, 0.5, 0.6; the two smallest in magnitude are negative.
    f6 = statistics["F6"]["comparison"]
    assert f6["difference"] == pytest.approx(0.25)
    assert f6["p_value"] == pytest.approx(5 / 64)
    assert f6["cliffs_delta"] == pytest.approx(19 / 36)

    # Holm correction over the two tested criteria; F7 has three paired recordings and is not tested.
    assert f8["p_holm"] == pytest.approx(2 / 64)
    assert f6["p_holm"] == pytest.approx(5 / 64)
    assert statistics["F7"]["comparison"] == {"n_recordings": 3}


def test_statistics_do_not_depend_on_record_order():
    records = make_test_set("A")
    assert criterion_statistics(records[::-1]) == criterion_statistics(records)


def test_only_decisive_verdicts_of_the_ground_truth_stage_count():
    records = verdict_records("A", "F8", F8_COUNTS)
    statistics = criterion_statistics(records)
    others = [
        {**records[0], "id": "r1#unparsed", "verdicts": {}},
        {**records[0], "id": "r1#other", "verdicts": {"F8": "unclear", "F1": "yes", "note": "no"}},
    ]
    assert criterion_statistics(records + others) == statistics
    assert criterion_statistics([]) == {}


def test_equal_rates_are_not_significant():
    counts = {f"r{index}": ((1, 1), (2, 2)) for index in range(1, 7)}
    comparison = criterion_statistics(verdict_records("A", "F8", counts))["F8"]["comparison"]
    assert comparison["n_recordings"] == 6
    assert comparison["difference"] == 0.0
    assert comparison["p_value"] == 1.0
    assert comparison["p_holm"] == 1.0
    assert comparison["cliffs_delta"] == 0.0
    assert comparison["ci95"] == (0.0, 0.0)


def test_average_statistics():
    test_sets = {
        "A": {
            "F8": {
                "mention_rate": 0.8,
                "ci95": (0.7, 0.9),
                "comparison": {"difference": 0.5, "ci95": (0.4, 0.7), "p_holm": 0.01, "cliffs_delta": 0.9},
            },
        },
        "B": {
            "F8": {
                "mention_rate": 0.6,
                "ci95": (0.5, 0.9),
                "comparison": {"difference": 0.3, "ci95": (0.1, 0.4), "p_holm": 0.03, "cliffs_delta": 0.7},
            },
            "F1": {"mention_rate": 0.9, "ci95": (0.85, 0.95), "comparison": {"n_recordings": 2}},
        },
    }
    average = average_statistics(test_sets)
    assert list(average) == ["F1", "F8"]

    f8 = average["F8"]
    assert f8["n_test_sets"] == 2
    assert f8["mention_rate"] == pytest.approx(0.7)
    assert f8["ci95"] == pytest.approx((0.7 - np.sqrt(0.02) / 2, 0.7 + np.sqrt(0.10) / 2))
    assert f8["comparison"]["difference"] == pytest.approx(0.4)
    assert f8["comparison"]["ci95"] == pytest.approx((0.4 - np.sqrt(0.05) / 2, 0.4 + np.sqrt(0.05) / 2))
    assert f8["comparison"]["max_p_holm"] == 0.03
    assert f8["comparison"]["min_cliffs_delta"] == 0.7

    assert average["F1"]["n_test_sets"] == 1
    assert average["F1"]["ci95"] == pytest.approx((0.85, 0.95))
    assert "comparison" not in average["F1"]

    rows = table_rows(average)
    assert [row["id"] for row in rows] == ["F1", "F8"]
    assert rows[1]["criterion"] == BY_ID["F8"].wording
    assert (rows[1]["stage"], rows[1]["rule"]) == ("N3", "N3.1")
    assert rows[1]["mention_rate"] == pytest.approx(70.0)
    assert rows[1]["difference_ci_low"] == pytest.approx(100 * (0.4 - np.sqrt(0.05) / 2))
    assert rows[0]["difference"] is None


def test_write_table(tmp_path):
    average = {
        "F8": {
            "n_test_sets": 2,
            "mention_rate": 0.7,
            "ci95": (0.6293, 0.8581),
            "comparison": {
                "difference": 0.4,
                "ci95": (0.2882, 0.5118),
                "max_p_holm": 1.2e-9,
                "min_cliffs_delta": 0.7,
            },
        },
        "F1": {"n_test_sets": 1, "mention_rate": 0.9, "ci95": (0.85, 0.95)},
    }
    path = tmp_path / "tables" / "rule_audit.csv"
    write_table(path, table_rows(average))

    with open(path, encoding="utf-8", newline="") as handle:
        header, first, second = list(csv.reader(handle))
    assert tuple(header) == TABLE_COLUMNS
    assert first == ["F1", "W", "W.1", BY_ID["F1"].wording, "90.0", "85.0", "95.0", "", "", "", "", ""]
    assert second[4:] == ["70.0", "62.9", "85.8", "+40.0", "+28.8", "+51.2", "1.2e-09", "0.700"]


def test_audit_statistics_groups_by_test_set():
    records = make_test_set("B") + make_test_set("A")
    results = audit_statistics(records, n_resamples=200)
    assert list(results["test_sets"]) == ["B", "A"]
    assert results["test_sets"]["A"] == criterion_statistics(make_test_set("A"), n_resamples=200)
    assert results["average"] == average_statistics(results["test_sets"])
    assert results["average"]["F8"]["mention_rate"] == pytest.approx(26 / 53)
    assert results["average"]["F8"]["comparison"]["max_p_holm"] == pytest.approx(2 / 64)


def test_command_line(tmp_path, capsys):
    verdicts = tmp_path / "verdicts.jsonl"
    records = make_test_set("A") + make_test_set("B")
    verdicts.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    output = tmp_path / "out" / "statistics.json"
    table = tmp_path / "out" / "table.csv"

    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(dest="command"), {"n_resamples": 200, "num_workers": 8})
    args = parser.parse_args(
        ["rule-audit", "stats", "--verdicts", str(verdicts), "--output", str(output), "--table", str(table)]
    )
    assert (args.n_resamples, args.seed, args.num_workers, args.max_retries) == (200, 42, 8, 3)
    args.run(args)

    results = json.loads(output.read_text(encoding="utf-8"))
    assert list(results["test_sets"]) == ["A", "B"]
    assert results["average"]["F6"]["mention_rate"] == pytest.approx(22 / 47)
    with open(table, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["id"] for row in rows] == ["F6", "F7", "F8"]
    assert rows[2]["mention_rate"] == "49.1"
    assert rows[1]["difference"] == ""
    assert "F8" in capsys.readouterr().out

    args = parser.parse_args(["rule-audit", "judge", "--verdicts", str(verdicts)])
    with pytest.raises(SystemExit):
        args.run(args)
