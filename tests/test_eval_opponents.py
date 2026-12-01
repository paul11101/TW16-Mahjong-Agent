import json

import pytest

from src.eval_opponents import load_eval_opponents
from src.rules.weighted_policy import BotStyleConfig, WeightedPolicyWrapper
from src.strategy.baseline import BaselinePolicy


def test_default_eval_profiles_are_fixed_and_build_seat_ordered_policies():
    config = load_eval_opponents()

    assert config.game_seeds == tuple(range(20261201, 20261301))
    baseline = config.create_policies("baseline_3")
    assert baseline[0] is None
    assert all(isinstance(policy, BaselinePolicy) for policy in baseline[1:])

    mixed = config.create_policies("mixed_styles")
    assert mixed[0] is None
    assert all(isinstance(policy, WeightedPolicyWrapper) for policy in mixed[1:])
    assert [policy.config for policy in mixed[1:]] == [
        BotStyleConfig(
            baseline_weight=0.25,
            shanten_weight=1.0,
            chi_bias=2.0,
            pong_bias=2.0,
            kong_bias=1.5,
            honor_keep_weight=0.0,
            safe_tile_weight=0.0,
        ),
        BotStyleConfig(
            baseline_weight=0.5,
            shanten_weight=0.5,
            chi_bias=-2.0,
            pong_bias=-1.5,
            kong_bias=-0.5,
            honor_keep_weight=1.0,
            safe_tile_weight=2.0,
        ),
        BotStyleConfig(
            baseline_weight=1.0,
            shanten_weight=0.25,
            chi_bias=0.25,
            pong_bias=0.25,
            kong_bias=0.25,
            honor_keep_weight=0.1,
            safe_tile_weight=0.25,
        ),
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"game_seeds": {"start": 1, "count": 0}}, "count must be positive"),
        (
            {
                "profiles": {
                    "broken": {
                        "candidate_seat": "east",
                        "opponents": [
                            {"seat": "south", "policy": "baseline"},
                            {"seat": "west", "policy": "baseline"},
                        ],
                    }
                }
            },
            "missing opponent seats",
        ),
    ],
)
def test_rejects_incomplete_or_unusable_eval_config(tmp_path, change, message):
    config = {
        "version": 1,
        "game_seeds": {"start": 10, "count": 2},
        "profiles": {
            "baseline_3": {
                "candidate_seat": "east",
                "opponents": [
                    {"seat": "south", "policy": "baseline"},
                    {"seat": "west", "policy": "baseline"},
                    {"seat": "north", "policy": "baseline"},
                ],
            }
        },
    }
    config.update(change)
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_eval_opponents(path)


def test_weighted_opponents_require_explicit_behavior_parameters(tmp_path):
    config = {
        "version": 1,
        "game_seeds": {"start": 10, "count": 1},
        "profiles": {
            "incomplete": {
                "candidate_seat": "east",
                "opponents": [
                    {
                        "seat": "south",
                        "policy": "weighted",
                        "style": "aggressive",
                        "parameters": {},
                    },
                    {"seat": "west", "policy": "baseline"},
                    {"seat": "north", "policy": "baseline"},
                ],
            }
        },
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid keys"):
        load_eval_opponents(path)
