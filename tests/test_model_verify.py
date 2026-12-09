"""W11 D1：model_verify 測試（假 backend，不需要 torch／checkpoint）。

    python -m pytest tests/test_model_verify.py -v
"""

import json

import pytest

from src.control.model_adapter import ModelPolicy
from src.control.model_verify import (
    format_report,
    load_cases,
    main,
    parse_case,
    sha_matches,
    verify_policy,
)
from src.strategy.action_mask import ACTION_SPACE_SIZE

HAND = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19, 20, 27, 33]


def raw_case(expected="discard_33", name="c1"):
    return {
        "name": name,
        "expected_action_id": expected,
        "observation": {
            "hand": HAND, "discards": [[], [], [], []], "melds": [[], [], [], []],
            "flowers": [[], [], [], []], "current_player": 0, "seat": 0,
            "remaining_tiles": 80, "round_wind": 0, "seat_wind": 0,
        },
        "legal_actions": [
            {"id": "discard_27", "action": "discard", "tile": 27, "tiles": [], "kong_type": None},
            {"id": "discard_33", "action": "discard", "tile": 33, "tiles": [], "kong_type": None},
        ],
    }


class Backend:
    """discard_33（索引 33）分數最高。"""

    def predict(self, features, mask):
        scores = [0.0] * ACTION_SPACE_SIZE
        scores[33] = 5.0
        return scores


class Broken:
    def predict(self, features, mask):
        raise RuntimeError("model crashed")


def test_sha_matches_prefix_and_rejects_short():
    assert sha_matches("9EDA083D32BC", "9eda083d")
    assert not sha_matches("9eda083d32bc", "00000000")
    with pytest.raises(ValueError):
        sha_matches("9eda083d", "9eda")


def test_parse_and_load_cases(tmp_path):
    case = parse_case(raw_case())
    assert case.expected_action_id == "discard_33" and len(case.legal_actions) == 2
    assert case.observation.hand == tuple(HAND)

    path = tmp_path / "samples.json"
    path.write_text(json.dumps({"cases": [raw_case()]}), encoding="utf-8")
    assert len(load_cases(path)) == 1
    path.write_text(json.dumps([raw_case(), raw_case(name="c2")]), encoding="utf-8")
    assert [c.name for c in load_cases(path)] == ["c1", "c2"]

    with pytest.raises(ValueError, match="不在合法選項"):
        parse_case(raw_case(expected="discard_1"))
    with pytest.raises(ValueError, match="格式錯誤"):
        parse_case({"observation": {}})
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="cases"):
        load_cases(path)


def test_matching_samples_pass():
    policy = ModelPolicy(Backend(), model_version="bc_v2-9eda083d")
    report = verify_policy(
        policy, [parse_case(raw_case())], sha256="9eda083d" + "0" * 56, expected_sha="9eda083d",
        output_check=lambda: (True, "shape=(1, 125)"),
    )

    assert report.ok and report.fallbacks == 0 and report.sha_ok and report.output_ok
    assert report.strategy_version == "model_bc_v2-9eda083d"
    assert report.cases[0].chosen == "discard_33"
    assert "✅ 模型可接入" in format_report(report)


def test_wrong_expected_action_fails():
    policy = ModelPolicy(Backend())
    case = parse_case(raw_case(expected="discard_27"))
    report = verify_policy(policy, [case])

    assert not report.ok and not report.cases[0].ok
    assert "預期 discard_27，實際 discard_33" in report.cases[0].note


def test_fallback_is_not_accepted_as_model_output():
    policy = ModelPolicy(Broken())
    report = verify_policy(policy, [parse_case(raw_case())])

    assert not report.ok and report.fallbacks == 2
    assert any("baseline" in p for p in report.problems)


def test_sha_mismatch_and_bad_output_format():
    policy = ModelPolicy(Backend())
    report = verify_policy(
        policy, sha256="a" * 64, expected_sha="9eda083d", output_check=lambda: (False, "shape=(1, 47)"),
    )

    assert not report.ok and report.sha_ok is False and report.output_ok is False
    assert len(report.problems) == 2

    missing = verify_policy(policy, expected_sha="9eda083d")
    assert missing.sha_ok is False


def test_output_check_exception_is_reported_not_raised():
    def boom():
        raise RuntimeError("load failed")

    report = verify_policy(ModelPolicy(Backend()), output_check=boom)
    assert report.output_ok is False and "load failed" in report.output_note


def test_main_reports_missing_checkpoint(capsys):
    assert main(["nope/none.pt"]) == 1
    assert "找不到 checkpoint" in capsys.readouterr().out