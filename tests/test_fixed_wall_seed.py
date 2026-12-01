import json
import random
from pathlib import Path

from src.rules.game_state import create_fixed_wall
from src.strategy.evaluation_plan import (
    EvaluationGame,
    make_game_state,
    make_table_policies,
)


def test_fixed_wall_seed_is_independent_of_global_random_and_strategy():
    wall_seed = 123456
    game = EvaluationGame(wall_seed, agent_seat=0)

    random.seed(1)
    random_policy_state = make_game_state(game)
    random_policies = make_table_policies(game, "random")

    random.seed(987654)
    baseline_policy_state = make_game_state(game)
    baseline_policies = make_table_policies(game, "baseline_v1")

    assert random_policy_state.wall == baseline_policy_state.wall
    assert len(create_fixed_wall(wall_seed)) == 144
    assert create_fixed_wall(wall_seed) == create_fixed_wall(wall_seed)
    assert random_policy_state.wall_open_index == baseline_policy_state.wall_open_index
    assert {
        seat: (player.hand.copy(), player.flowers.copy())
        for seat, player in random_policy_state.players.items()
    } == {
        seat: (player.hand.copy(), player.flowers.copy())
        for seat, player in baseline_policy_state.players.items()
    }

    random_policy_state.draw_tile(player_id=0)
    baseline_policy_state.draw_tile(player_id=0)
    assert random_policy_state.draw_history == baseline_policy_state.draw_history
    assert (
        random_policy_state.flower_replacement_order
        == baseline_policy_state.flower_replacement_order
    )
    assert len(random_policies) == len(baseline_policies) == 4
