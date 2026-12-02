from sleepvlm.inference.parser import parse_staging_output, staging_record


def test_fenced_json():
    text = '```json\n{\n  "reasoning_text": "Alpha rhythm in O2-M1.",\n  "applicable_rules": ["W.1"],\n  "sleep_stage": "W"\n}\n```'
    parsed = parse_staging_output(text)
    assert (parsed.stage, parsed.rules, parsed.rationale, parsed.error) == ("W", ["W.1"], "Alpha rhythm in O2-M1.", None)


def test_bare_json_with_rule_string_and_trailing_comma():
    parsed = parse_staging_output('{"applicable_rules": "N2.1, N2.2", "sleep_stage": "n2",}')
    assert parsed.stage == "N2"
    assert parsed.rules == ["N2.1", "N2.2"]
    assert parsed.rationale is None


def test_rules_of_unexpected_type_are_dropped():
    for value in ("3", "true", '{"W.1": 1}', "null"):
        parsed = parse_staging_output('{"applicable_rules": %s, "sleep_stage": "W"}' % value)
        assert parsed.stage == "W" and parsed.rules == []


def test_invalid_outputs_report_an_error():
    for text in ("no json here", '{"sleep_stage": "N4"}', '{"sleep_stage": ', "[1, 2]"):
        parsed = parse_staging_output(text)
        assert parsed.stage is None and parsed.error


def test_staging_record_keeps_window_fields():
    window = {"id": "rec#3", "dataset": "D", "recording": "rec", "epoch": 3, "stage": "R", "images": ["a", "b", "c"]}
    record = staging_record(window, '{"reasoning_text": "x", "applicable_rules": ["R.1"], "sleep_stage": "R"}')
    assert record["pred_stage"] == "R" and record["applicable_rules"] == ["R.1"]
    assert record["id"] == "rec#3" and record["parse_error"] is None
    assert staging_record(window, "garbage")["pred_stage"] is None


def test_typographic_quotes_inside_a_valid_object_are_kept():
    text = '{"reasoning_text": "A so-called “K complex” at 12 s.", "applicable_rules": ["N2.1"], "sleep_stage": "N2"}'
    parsed = parse_staging_output(text)
    assert parsed.stage == "N2" and parsed.rules == ["N2.1"]
    assert parsed.rationale == "A so-called “K complex” at 12 s."


def test_typographic_quotes_as_delimiters_are_repaired():
    parsed = parse_staging_output("{“sleep_stage”: “R”, “applicable_rules”: [“R.1”],}")
    assert parsed.stage == "R" and parsed.rules == ["R.1"]
