import json
import random

from src.common.schemas import ActionType
from src.eval_arena import _ActionGuard, _make_initial_state, run_rotated_match
from src.eval_metrics import export_eval_report, summarize_eval_results
from src.eval_opponents import build_eval_opponents
from src.rules.game_state import create_shuffled_wall
from src.rules.rule import RulesetConfig
from src.strategy.baseline import BaselinePolicy
from src.strategy.interfaces import LegalAction
from src.strategy.shanten import Taiwan16ShantenCalculator


def _baseline():
    return BaselinePolicy(Taiwan16ShantenCalculator())


class InvalidAgent:
    def decide(self, _observation, _legal_actions):
        return LegalAction("invalid", ActionType.DISCARD, 33)


def test_seeded_wall_and_deal_are_independent_of_global_random_state():
    config = RulesetConfig()
    random.seed(1)
    first_wall = create_shuffled_wall(random.Random(20261201))
    first = _make_initial_state(20261201, 0, config, 0)
    random.seed(999)
    second_wall = create_shuffled_wall(random.Random(20261201))
    second = _make_initial_state(20261201, 0, config, 3)

    assert len(first_wall) == 144
    assert first_wall == second_wall
    assert first.wall == second.wall
    assert {
        seat: player.hand for seat, player in first.players.items()
    } == {
        seat: player.hand for seat, player in second.players.items()
    }
    assert {
        seat: player.flowers for seat, player in first.players.items()
    } == {
        seat: player.flowers for seat, player in second.players.items()
    }

    first_draws = [first.draw_tile(config=config) for _ in range(5)]
    second_draws = [second.draw_tile(config=config) for _ in range(5)]
    assert first_draws == second_draws


def test_rotation_returns_four_zero_sum_games_and_exports_reports(tmp_path):
    results = run_rotated_match(_baseline(), build_eval_opponents(8), 20261201)

    assert [result.target_seat for result in results] == [0, 1, 2, 3]
    assert all(result.wall_seed == 20261201 for result in results)
    assert all(sum(result.game_result.score_delta.values()) == 0 for result in results)
    summary = summarize_eval_results(results)
    assert summary["games"] == 4
    assert summary["illegal_action_count"] == 0

    json_path, csv_path = export_eval_report(results, tmp_path / "report")
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["summary"]["games"] == 4
    assert len(report["games"]) == 4
    assert len(csv_path.read_text(encoding="utf-8-sig").splitlines()) == 5


def test_arena_guard_intercepts_an_illegal_action():
    pass_action = LegalAction("pass", ActionType.PASS)
    guard = _ActionGuard(InvalidAgent(), seat=2)

    decision = guard.decide(None, (pass_action,))

    assert decision.action == pass_action
    assert len(guard.intercepted) == 1
    assert guard.intercepted[0]["seat"] == 2
