import csv
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from sleepvlm.data.dataset import build_sft_records, read_jsonl, staging_target
from sleepvlm.prompts import load_prompt
from sleepvlm.training import rft

MICRO_SIGN = chr(0x00B5)
RATIONALE = f'Alpha rhythm at 10 Hz in O2-M1 for 20 s; the "posterior" amplitude is 40 {MICRO_SIGN}V.'
# One character each of the CJK, Hiragana, Katakana, Hangul, Cyrillic, Arabic, Thai, and Devanagari blocks.
NON_LATIN_CODE_POINTS = (0x7761, 0x3042, 0x30A2, 0xD55C, 0x0430, 0x0639, 0x0E01, 0x0915)


def _response(stage, rules=None, rationale=None):
    return f"```json\n{staging_target(stage, rules, rationale)}\n```"


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class FakeScorer:
    def __init__(self, gains):
        self.returned = gains
        self.calls = []

    def gains(self, images, responses):
        self.calls.append((images, responses))
        return self.returned[: len(responses)]


class FakeClient:
    def __init__(self):
        self.requests = []

    def complete(self, messages, **options):
        self.requests.append((messages, options))
        return {"outputs": [f"response {index}" for index in range(options["n"])], "prompt_tokens": 0}


def test_english_check_rejects_non_latin_scripts():
    assert rft.is_english(RATIONALE)
    assert rft.is_english(f"Alpha ({chr(0x03B1)}) rhythm; na{chr(0x00EF)}ve labels.")
    for code_point in NON_LATIN_CODE_POINTS:
        assert not rft.is_english(f"Alpha rhythm{chr(code_point)} in O2-M1.")
    assert not rft.is_english("   ")


def test_english_check_block_limits():
    blocks = (
        (0x0400, 0x04FF), (0x0600, 0x06FF), (0x0900, 0x097F), (0x0E00, 0x0E7F), (0x1100, 0x11FF),
        (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF), (0xF900, 0xFAFF),
    )
    for first, last in blocks:
        assert not rft.is_english(f"a{chr(first)}") and not rft.is_english(f"a{chr(last)}")
        assert rft.is_english(f"a{chr(first - 1)}") and rft.is_english(f"a{chr(last + 1)}")


def test_response_matching_the_annotation_is_eligible():
    assert rft.is_eligible(_response("W", ["W.1", "W.2"], RATIONALE), "W", ["W.1", "W.2"])
    assert rft.is_eligible(_response("W", ["W.2", "W.1"], RATIONALE), "W", ["W.1", "W.2"])
    assert rft.is_eligible(_response("W", ["W.1", "W.2", "W.1"], RATIONALE), "W", ["W.1", "W.2"])
    assert rft.is_eligible(staging_target("N2", ["N2.1"], RATIONALE), "N2", ["N2.1"])


def test_ineligible_responses():
    annotation = ("W", ["W.1", "W.2"])
    assert not rft.is_eligible("The epoch shows alpha rhythm.", *annotation)
    assert not rft.is_eligible('```json\n{"reasoning_text": "Alpha rhythm', *annotation)
    assert not rft.is_eligible(_response("N1", ["W.1", "W.2"], RATIONALE), *annotation)
    assert not rft.is_eligible(_response("W", ["W.1"], RATIONALE), *annotation)
    assert not rft.is_eligible(_response("W", ["W.1", "W.2", "W.3"], RATIONALE), *annotation)
    assert not rft.is_eligible(_response("W", None, RATIONALE), *annotation)
    assert not rft.is_eligible(_response("W", ["W.1", "W.2"]), *annotation)
    assert not rft.is_eligible(_response("W", ["W.1", "W.2"], "  "), *annotation)
    numeric_rationale = '{"reasoning_text": 3, "applicable_rules": ["W.1", "W.2"], "sleep_stage": "W"}'
    assert not rft.is_eligible(numeric_rationale, *annotation)
    assert not rft.is_eligible(_response("W", ["W.1", "W.2"], RATIONALE + chr(0x7761)), *annotation)


def test_rationale_char_span_covers_the_json_string():
    response = _response("W", ["W.1"], RATIONALE)
    start, end = rft.rationale_char_span(response)
    assert response[start - 1] == '"' and response[end] == '"'
    assert json.loads(f'"{response[start:end]}"') == RATIONALE
    assert rft.rationale_char_span(_response("W", ["W.1"])) is None


def test_rationale_token_span_from_offsets():
    offsets = [(0, 2), (2, 5), (5, 9), (9, 12), (12, 15)]
    assert rft.rationale_token_span(offsets, (5, 9)) == (2, 3)
    assert rft.rationale_token_span(offsets, (2, 12)) == (1, 4)
    assert rft.rationale_token_span(offsets, (0, 15)) == (0, 5)
    assert rft.rationale_token_span(offsets, (15, 20)) is None
    assert rft.rationale_token_span(offsets, (5, 5)) is None


def test_rationale_token_span_at_tokens_crossing_the_boundaries():
    offsets = [(0, 2), (2, 5), (5, 9), (9, 12), (12, 15)]
    assert rft.rationale_token_span(offsets, (4, 10)) == (1, 3)
    assert rft.rationale_token_span(offsets, (4, 12)) == (1, 4)
    assert rft.rationale_token_span(offsets, (5, 11)) == (2, 3)
    assert rft.rationale_token_span(offsets, (10, 11)) is None


def test_rationale_token_span_on_a_tokenized_response():
    response = _response("N2", ["N2.1"], RATIONALE)
    offsets = [match.span() for match in re.finditer(r"\w+| ?[^\w\s]+\n*|\s+", response)]
    tokens = [response[start:end] for start, end in offsets]
    char_start, char_end = rft.rationale_char_span(response)
    first, last = rft.rationale_token_span(offsets, (char_start, char_end))
    assert tokens[first - 1] == ' "' and tokens[last] == '.",\n'
    assert "".join(tokens[first:last]) == response[char_start : char_end - 1]


def test_rationale_positions_follow_the_last_end_of_turn():
    end_of_turn, padding = 1, 0
    prompt = [9, 9, end_of_turn, 9, 9, 9]
    response = [5, 6, 7, 8]
    input_ids = prompt + response + [end_of_turn, 3, padding, padding]
    assert rft.rationale_positions(input_ids, response, (1, 3), end_of_turn) == (7, 9)
    assert rft.rationale_positions(input_ids[:-2], response, (0, 4), end_of_turn) == (6, 10)
    with pytest.raises(ValueError):
        rft.rationale_positions(input_ids, [5, 6, 7], (1, 3), end_of_turn)


def test_smallest_gain_is_selected():
    assert rft.select_response([None, 0.5, -1.25, None, 2.0]) == 2
    assert rft.select_response([0.5, -1.25, -1.25]) == 1
    assert rft.select_response([float("nan"), float("inf"), 3.0]) == 2
    assert rft.select_response([None, None]) is None
    assert rft.select_response([]) is None


def _candidate_record(outputs, epoch=7):
    return {
        "id": f"sub-02#{epoch}",
        "dataset": "MASS-SS3",
        "recording": "sub-02",
        "epoch": epoch,
        "stage": "N2",
        "images": [f"MASS-SS3/images/sub-02/{index}_N2.png" for index in (epoch - 1, epoch, epoch + 1)],
        "rules": ["N2.1"],
        "outputs": outputs,
    }


def test_selection_scores_only_eligible_responses(tmp_path):
    outputs = [
        _response("N2", ["N2.1"], "K complex at 12 s in F4-M1."),
        _response("N3", ["N2.1"], "Slow waves in F4-M1."),
        "unparsable",
        _response("N2", ["N2.1"], "Sleep spindle at 4 s in C4-M1."),
        _response("N2", ["N2.1", "N2.2"], "K complex at 12 s in F4-M1."),
    ]
    scorer = FakeScorer([0.4, -0.9])
    result = rft.select_for_epoch(scorer, _candidate_record(outputs), tmp_path)

    images, responses = scorer.calls[0]
    assert responses == [outputs[0], outputs[3]]
    assert images == [str(Path(tmp_path) / f"MASS-SS3/images/sub-02/{index}_N2.png") for index in (6, 7, 8)]
    assert result["gains"] == [0.4, None, None, -0.9, None]
    assert result["selected"] == 3 and result["output"] == outputs[3]
    assert "outputs" not in result and result["id"] == "sub-02#7" and result["rules"] == ["N2.1"]


def test_epoch_without_eligible_response_is_not_scored(tmp_path):
    scorer = FakeScorer([])
    record = _candidate_record(["unparsable", _response("W", ["W.1"], "Alpha rhythm in O2-M1.")])
    result = rft.select_for_epoch(scorer, record, tmp_path)
    assert scorer.calls == []
    assert result["gains"] == [None, None] and result["selected"] is None and result["output"] is None


def test_selection_file_is_resumable(tmp_path):
    outputs = [_response("N2", ["N2.1"], "Sleep spindle at 4 s.")]
    records = [_candidate_record(outputs, epoch) for epoch in (3, 4, 5)]
    path = tmp_path / "rft" / "selected.jsonl"
    assert rft.select_responses(FakeScorer([0.1]), records[:2], tmp_path, path) == 2

    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"id": "sub-02#5", "gains": [0.')
    assert rft.completed_ids(path) == {"sub-02#3", "sub-02#4"}

    scorer = FakeScorer([0.2])
    assert rft.select_responses(scorer, records, tmp_path, path) == 1
    assert len(scorer.calls) == 1
    assert [(record["id"], record["gains"]) for record in read_jsonl(path)] == [
        ("sub-02#3", [0.1]),
        ("sub-02#4", [0.1]),
        ("sub-02#5", [0.2]),
    ]


def _coarse_data(tmp_path, image_stages=("W", "W", "N1", "N2", "N2")):
    stages = ("W", "W", "N1", "N2", "N2")
    rules = ("", "W.1, W.2", "N1.2", "N2.1", "")
    images_dir = tmp_path / "data" / "MASS-SS3" / "images" / "sub-02"
    images_dir.mkdir(parents=True)
    for epoch, stage in enumerate(image_stages):
        (images_dir / f"{epoch}_{stage}.png").write_bytes(b"")
    rows = [
        {
            "custom_id": f"sub-02#{epoch}_{stage}",
            "Subject": "sub-02",
            "N": epoch,
            "Stage": stage,
            "applicable_rules": rules[epoch],
        }
        for epoch, stage in enumerate(stages)
    ]
    _write_csv(tmp_path / "MASS-EX" / "annotations" / "coarse" / "sub-02.csv", rows)
    return tmp_path / "data", tmp_path / "MASS-EX"


def test_sampling_targets_join_windows_and_annotations(tmp_path):
    data_root, massex_dir = _coarse_data(tmp_path)
    targets = rft.sampling_targets(data_root, massex_dir, ["sub-02"])
    assert [target["id"] for target in targets] == ["sub-02#1", "sub-02#2", "sub-02#3"]
    assert [target["stage"] for target in targets] == ["W", "N1", "N2"]
    assert [target["rules"] for target in targets] == [["W.1", "W.2"], ["N1.2"], ["N2.1"]]
    assert targets[1]["images"] == [f"MASS-SS3/images/sub-02/{name}.png" for name in ("1_W", "2_N1", "3_N2")]
    assert (targets[1]["dataset"], targets[1]["recording"], targets[1]["epoch"]) == ("MASS-SS3", "sub-02", 2)


def test_sampling_targets_require_matching_stage_labels(tmp_path):
    data_root, massex_dir = _coarse_data(tmp_path, image_stages=("W", "W", "N2", "N2", "N2"))
    with pytest.raises(ValueError, match="sub-02#2"):
        rft.sampling_targets(data_root, massex_dir, ["sub-02"])


def _requested_images(client):
    return sorted(
        [part["image"] for part in messages[1]["content"] if part["type"] == "image"]
        for messages, _ in client.requests
    )


def test_sampling_requests_and_resumption(tmp_path):
    data_root, massex_dir = _coarse_data(tmp_path)
    targets = rft.sampling_targets(data_root, massex_dir, ["sub-02"])
    path = tmp_path / "rft" / "candidates.jsonl"

    client = FakeClient()
    assert rft.sample_responses(client, targets[:2], data_root, path, num_workers=2) == 2
    for messages, options in client.requests:
        assert options == {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1024, "n": 60}
        assert messages[0] == {"role": "system", "content": load_prompt("sft_fine")}
    expected = sorted([str(data_root / image) for image in target["images"]] for target in targets[:2])
    assert _requested_images(client) == expected

    client = FakeClient()
    assert rft.sample_responses(client, targets, data_root, path, num_samples=4, num_workers=2) == 1
    assert len(client.requests) == 1 and client.requests[0][1]["n"] == 4
    stored = read_jsonl(path)
    assert [record["id"] for record in stored] == ["sub-02#1", "sub-02#2", "sub-02#3"]
    assert [len(record["outputs"]) for record in stored] == [60, 60, 4]
    assert stored[0]["rules"] == ["W.1", "W.2"] and stored[0]["stage"] == "W"


class FailingClient(FakeClient):
    def complete(self, messages, **options):
        if self.requests:
            raise RuntimeError("Request failed.")
        return super().complete(messages, **options)


def test_sampling_resumes_after_a_failed_request(tmp_path):
    data_root, massex_dir = _coarse_data(tmp_path)
    targets = rft.sampling_targets(data_root, massex_dir, ["sub-02"])
    path = tmp_path / "rft" / "candidates.jsonl"

    with pytest.raises(RuntimeError):
        rft.sample_responses(FailingClient(), targets, data_root, path, num_workers=1)
    assert [record["id"] for record in read_jsonl(path)] == ["sub-02#1"]

    assert rft.sample_responses(FakeClient(), targets, data_root, path, num_workers=1) == 2
    assert [record["id"] for record in read_jsonl(path)] == ["sub-02#1", "sub-02#2", "sub-02#3"]


def test_shards_partition_the_sampled_records(tmp_path):
    path = tmp_path / "candidates.jsonl"
    path.write_text("".join(json.dumps({"id": str(index)}) + "\n" for index in range(5)), encoding="utf-8")
    shards = [[record["id"] for record in rft.iter_candidates(path, 2, index)] for index in range(2)]
    assert shards == [["0", "2", "4"], ["1", "3"]]
    assert [record["id"] for record in rft.iter_candidates(path)] == ["0", "1", "2", "3", "4"]


def _fine_records(tmp_path):
    stages = ("W", "W", "N1", "N2", "N2")
    rules = ("", "W.1", "N1.2", "N2.1", "")
    rows = [
        {
            "custom_id": f"sub-01#{epoch}_{stage}",
            "Subject": "sub-01",
            "N": epoch,
            "Stage": stage,
            "reasoning_text": RATIONALE if rules[epoch] else "",
            "applicable_rules": rules[epoch],
        }
        for epoch, stage in enumerate(stages)
    ]
    _write_csv(tmp_path / "MASS-EX" / "annotations" / "fine" / "sub-01.csv", rows)
    return list(build_sft_records(tmp_path / "MASS-EX", {"fine": ["sub-01"]}))


def _selection(epoch, output):
    record = _candidate_record([], epoch)
    del record["outputs"]
    return {**record, "gains": [], "selected": None if output is None else 0, "output": output}


def test_mixing_includes_every_sample_once(tmp_path):
    fine = _fine_records(tmp_path)
    selections = [
        _selection(5, _response("N2", ["N2.1"], RATIONALE)),
        _selection(3, None),
        _selection(4, "  " + _response("N2", ["N2.1"], " Sleep spindle at 4 s. ") + "\n"),
    ]
    records = rft.mix_records(selections, fine, seed=0)
    order = [record["id"] for record in records]

    assert Counter(record["track"] for record in records) == {"fine": 3, "rft": 2}
    assert sorted(order) == ["sub-01#1", "sub-01#2", "sub-01#3", "sub-02#4", "sub-02#5"]
    assert order == [record["id"] for record in rft.mix_records(selections[::-1], fine, seed=0)]
    assert order != [record["id"] for record in rft.mix_records(selections, fine, seed=1)]

    with pytest.raises(ValueError, match="sub-02#5"):
        rft.mix_records(selections + selections[:1], fine)

    unselected = rft.mix_records([_selection(3, None)], fine)
    assert sorted(record["id"] for record in unselected) == ["sub-01#1", "sub-01#2", "sub-01#3"]


def test_selected_response_takes_the_fine_sample_format(tmp_path):
    fine = {record["id"]: record for record in _fine_records(tmp_path)}["sub-01#3"]
    sample = rft.rft_record(_selection(4, _response("N2", ["N2.1"], RATIONALE)), load_prompt("sft_fine"))

    assert set(sample) == set(fine) and sample["id"] == "sub-02#4"
    assert [message["role"] for message in sample["messages"]] == ["system", "user", "assistant"]
    assert sample["messages"][0] == fine["messages"][0]
    assert sample["messages"][2] == fine["messages"][2]
    images = [part["image"] for part in sample["messages"][1]["content"] if part["type"] == "image"]
    assert images == [f"MASS-SS3/images/sub-02/{index}_N2.png" for index in (3, 4, 5)]
    labels = [part["text"] for part in sample["messages"][1]["content"] if part["type"] == "text"]
    assert labels == [part["text"] for part in fine["messages"][1]["content"] if part["type"] == "text"]
