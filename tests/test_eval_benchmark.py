import json
from pathlib import Path

import pytest

from src.common.schemas import ActionType
from src.rules.rule import RuleMechanics, RulesetConfig
from src.strategy.evaluation_game import play_round
from src.strategy.interfaces import Decision, LegalAction
from scripts import run_eval_benchmark as benchmark
from tests.test_strategy_evaluation_game import Policy, WIN_HAND, fixed_state


class FirstLegalPolicy:
    strategy_version = "test_model"
    model_decisions = 0
    fallback_decisions = 0
    fallback_reasons = {}
    timeouts = 0
    checkpoint_sha256 = "test-checksum"

    def decide(self, observation, legal_actions):
        self.model_decisions += 1
        return Decision(legal_actions[0], 0.0, "test")


def test_seed_loader_validates_and_reads_fixed_seed_list(tmp_path):
    seed_file = tmp_path / "seeds.json"
    seed_file.write_text(
        json.dumps({"version": 1, "wall_seeds": [11, 12]}),
        encoding="utf-8",
    )

    assert benchmark.load_wall_seeds(seed_file) == (11, 12)


def test_model_and_baseline_benchmark_runs_same_complete_rotation(monkeypatch):
    monkeypatch.setattr(benchmark, "build_policy", lambda *args, **kwargs: FirstLegalPolicy())

    report = benchmark.run_benchmark(
        [12],
        [("test-v1", Path("checkpoint.pt"))],
        progress=False,
    )

    assert report["game_count_per_run"] == 4
    assert report["baseline"]["completed_games"] == 4
    model = report["models"][0]
    assert model["completed_games"] == 4
    assert model["complete"] is True
    assert model["valid_model_run"] is True
    assert model["seat_rotation"]["cycles"] == 1
    assert all(
        sum(int(delta) for delta in row["score_delta"].values()) == 0
        for row in model["rounds"]
    )
    assert model["rule_impact"]["illegal_action_interceptions"] == 0


def test_illegal_action_is_intercepted_and_counted():
    legal = LegalAction("pass", ActionType.PASS)

    class InvalidPolicy:
        def decide(self, observation, legal_actions):
            return Decision(LegalAction("not_legal", ActionType.DISCARD, 3), 0.0, "invalid")

    wrapper = benchmark.InterceptingPolicy(InvalidPolicy(), seat=2)
    decision = wrapper.decide(None, [legal])

    assert decision.action == legal
    assert len(wrapper.interceptions) == 1
    assert wrapper.interceptions[0]["seat"] == 2


def test_strict_pass_rule_blocked_win_is_observed():
    state = fixed_state({0: [31], 1: WIN_HAND[:-1]})
    state.players[1].passed_win = True
    blocked_seats = []
    policies = [Policy(discard=31), Policy(), Policy(), Policy()]

    with pytest.raises(RuntimeError, match="exceeded"):
        play_round(
            state,
            policies,
            RulesetConfig(rule_mechanics=RuleMechanics(strict_pass_rule=True)),
            max_steps=1,
            on_furiten_win_blocked=blocked_seats.append,
        )

    assert blocked_seats == [1]
