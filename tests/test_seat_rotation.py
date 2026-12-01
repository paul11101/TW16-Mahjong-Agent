from dataclasses import replace

import pytest

from src.rules.game_result import WinType
from src.rules.rule import RulesetConfig
from src.strategy.evaluation_metrics import (
    summarize_seat_rotations,
    validate_round_scoring_consistency,
)
from src.strategy.evaluation_game import play_round
from src.strategy.evaluation_plan import make_game_state, make_table_policies
from src.strategy.seat_rotation_evaluation import (
    build_seat_rotation_games,
    evaluate_seat_rotation,
)
from tests.test_strategy_evaluation_metrics import make_record


def test_seat_rotation_builds_four_seats_for_one_wall_seed():
    games = build_seat_rotation_games([20261201])

    assert len(games) == 4
    assert [game.agent_seat for game in games] == [0, 1, 2, 3]
    assert [game.dealer for game in games] == [0, 0, 0, 0]
    assert {game.wall_seed for game in games} == {20261201}


def test_seat_rotation_summary_reports_score_and_action_rates():
    records = [
        make_record(20261201, 0, WinType.SELF_DRAW, winners=(0,)),
        make_record(20261201, 1, WinType.DISCARD_WIN, winners=(1,), loser=2),
        make_record(20261201, 2, WinType.DISCARD_WIN, winners=(3,), loser=2),
        make_record(20261201, 3),
    ]

    summary = summarize_seat_rotations(records)

    assert summary["cycles"] == 1
    assert summary["games"] == 4
    east = summary["seat_breakdown"]["east"]
    assert east["self_draw_rate"] == 1.0
    assert east["win_rate"] == 1.0
    west = summary["seat_breakdown"]["west"]
    assert west["deal_in_rate"] == 1.0
    north = summary["seat_breakdown"]["north"]
    assert north["deal_in_rate"] == 0.0


def test_seat_rotation_requires_a_complete_cycle():
    records = [
        make_record(seed, seat)
        for seed in (1,)
        for seat in (0, 1, 2)
    ]

    with pytest.raises(ValueError, match="complete"):
        summarize_seat_rotations(records)


def test_seat_rotation_runner_executes_complete_seed_cycle():
    report = evaluate_seat_rotation("baseline_v1", [12], max_steps=500)

    assert report["planned"] == report["completed"] == 4
    assert report["failed"] == 0
    assert report["complete"] is True
    rotation = report["seat_rotations"]
    assert rotation["cycles"] == 1
    assert rotation["games"] == 4


def test_scoring_consistency_rejects_non_zero_sum_result():
    game = build_seat_rotation_games([12])[0]
    config = RulesetConfig()
    state = make_game_state(game, config)
    result = play_round(
        state,
        make_table_policies(game, "baseline_v1"),
        config,
    )
    validate_round_scoring_consistency(state, result, config)

    bad_delta = dict(result.score_delta)
    bad_delta[0] += 1
    with pytest.raises(ValueError, match="zero-sum"):
        validate_round_scoring_consistency(
            state,
            replace(result, score_delta=bad_delta),
            config,
        )


def test_seat_rotation_rejects_duplicate_seat_records():
    record = make_record(1, 0)
    with pytest.raises(ValueError, match="unique"):
        summarize_seat_rotations([record, record])
