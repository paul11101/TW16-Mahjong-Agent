import json

from src.common.schemas import ActionType
from src.rules.rule import RulesetConfig
from src.strategy.baseline import BaselinePolicy
from src.strategy.interfaces import Decision, LegalAction, Observation
from scripts import eval_bc_agent
from scripts.eval_bc_agent import (
    GuardedAgent,
    _make_opponent,
    _make_game_state,
    _write_csv,
    load_eval_suite,
    run_evaluation,
)


class InvalidAgent:
    def decide(self, observation, legal_actions):
        return LegalAction("invalid", ActionType.DISCARD, 33)


def test_eval_suite_loads_fixed_seeds_and_all_required_lineups():
    suite = load_eval_suite("configs/eval_suite.json")

    assert len(suite.wall_seeds) == 25
    assert {lineup.name for lineup in suite.lineups} == {
        "baseline_3",
        "aggressive_3",
        "menzen_defensive_3",
        "balanced_3",
        "mixed_styles",
        "seeded_random_3",
    }


def test_seeded_random_opponents_replay_the_same_actions():
    suite = load_eval_suite("configs/eval_suite.json")
    spec = next(
        lineup.opponents[0]
        for lineup in suite.lineups
        if lineup.name == "seeded_random_3"
    )
    left = _make_opponent(spec, suite, wall_seed=13, seat=2)
    right = _make_opponent(spec, suite, wall_seed=13, seat=2)
    observation = Observation(
        (0, 1, 2), ((),) * 4, ((),) * 4, ((),) * 4, 0, 0,
    )
    actions = (
        LegalAction("discard_0", ActionType.DISCARD, 0),
        LegalAction("discard_1", ActionType.DISCARD, 1),
    )

    assert [
        left.decide(observation, actions).action
        for _ in range(20)
    ] == [
        right.decide(observation, actions).action
        for _ in range(20)
    ]


def test_illegal_action_guard_intercepts_and_records_output():
    guard = GuardedAgent(InvalidAgent(), seat=2, label="candidate")
    pass_action = LegalAction("pass", ActionType.PASS)

    decision = guard.decide(None, (pass_action,))

    assert isinstance(decision, Decision)
    assert decision.action == pass_action
    assert len(guard.illegal_actions) == 1
    assert guard.illegal_actions[0]["seat"] == 2


def test_same_wall_seed_recreates_initial_hands_and_wall():
    suite = load_eval_suite("configs/eval_suite.json")
    first = _make_game_state(
        suite.wall_seeds[0], suite.dealer_seat, RulesetConfig(),
    )
    second = _make_game_state(
        suite.wall_seeds[0], suite.dealer_seat, RulesetConfig(),
    )

    assert first.wall == second.wall
    assert {
        seat: player.hand for seat, player in first.players.items()
    } == {
        seat: player.hand for seat, player in second.players.items()
    }


def test_one_complete_rotation_exports_json_ready_rows_and_csv(tmp_path):
    suite = load_eval_suite("configs/eval_suite.json")
    report = run_evaluation(
        suite,
        agent=BaselinePolicy(),
        agent_name="dummy-baseline",
        lineups=["baseline_3"],
        wall_seeds=[suite.wall_seeds[0]],
        max_steps=500,
    )

    assert report["planned_games"] == report["completed_games"] == 4
    assert report["failed_games"] == 0
    assert report["summary"]["games"] == 4
    assert report["summary"]["mean_fans_per_game"] == (
        report["summary"]["total_fans"] / report["summary"]["games"]
    )
    metadata = report["metadata"]
    assert metadata["model_version"] == "dummy-baseline"
    assert metadata["completed_games"] == 4
    assert metadata["fallback_count"] == 0
    assert metadata["opponent_lineup"][0]["name"] == "baseline_3"
    assert metadata["opponent_lineup"][0]["opponents"][0]["policy"] == "baseline"
    assert metadata["win_rate"] == report["summary"]["win_rate"]
    assert metadata["draw_tenpai"] == report["summary"]["draw_tenpai"]
    assert metadata["draw_tenpai_rate"] == report["summary"]["draw_tenpai_rate"]
    assert all(
        sum(row["score_delta"].values()) == 0
        for row in report["games"]
    )

    csv_path = tmp_path / "eval.csv"
    _write_csv(csv_path, report["games"])
    csv_text = csv_path.read_text(encoding="utf-8-sig")
    assert "agent_score_delta" in csv_text
    assert len(csv_text.splitlines()) == 5

    json.dumps(report, ensure_ascii=False)


def test_report_metadata_records_weighted_opponent_parameters():
    suite = load_eval_suite("configs/eval_suite.json")
    report = run_evaluation(
        suite,
        agent=BaselinePolicy(),
        agent_name="dummy-baseline",
        lineups=["aggressive_3"],
        wall_seeds=[suite.wall_seeds[0]],
    )

    metadata = report["metadata"]
    assert metadata["eval_env_version"] == "1.0.0"
    assert metadata["ruleset_version"] == "1.0.0"
    assert metadata["wall_seeds"] == [suite.wall_seeds[0]]
    opponents = metadata["opponent_lineup"][0]["opponents"]
    assert opponents[0]["policy"] == "weighted"
    assert opponents[0]["style"] == "aggressive"
    assert opponents[0]["style_parameters"] == {
        "baseline_weight": 0.25,
        "shanten_weight": 1.0,
        "chi_bias": 2.0,
        "pong_bias": 2.0,
        "kong_bias": 1.5,
        "honor_keep_weight": 0.0,
        "safe_tile_weight": 0.0,
    }


def test_illegal_actions_are_kept_when_a_game_later_fails(monkeypatch):
    suite = load_eval_suite("configs/eval_suite.json")
    pass_action = LegalAction("pass", ActionType.PASS)

    def fail_after_invalid_action(state, policies, config, **kwargs):
        assert state is not None
        assert isinstance(config, RulesetConfig)
        assert kwargs["max_steps"] == 500
        candidate = next(policy for policy in policies if policy.label == "InvalidAgent")
        candidate.decide(None, (pass_action,))
        raise RuntimeError("injected failure")

    monkeypatch.setattr(eval_bc_agent, "play_round", fail_after_invalid_action)
    report = run_evaluation(
        suite,
        agent=InvalidAgent(),
        lineups=["baseline_3"],
        wall_seeds=[suite.wall_seeds[0]],
    )

    assert report["completed_games"] == 0
    assert report["failed_games"] == 4
    assert report["summary"]["illegal_actions"] == 4
    assert report["summary"]["agent_illegal_actions"] == 4
    assert report["games"][0]["illegal_actions"][0]["requested"]["id"] == "invalid"
