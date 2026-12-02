from src.eval_opponents import build_eval_opponents
from src.rules.weighted_policy import WeightedPolicyWrapper
from src.strategy.baseline import BaselinePolicy, RandomPolicy


def test_standard_lineup_contains_fixed_representative_policies():
    first = build_eval_opponents(123)
    second = build_eval_opponents(123)

    assert len(first) == 3
    assert isinstance(first[0], BaselinePolicy)
    assert isinstance(first[1], WeightedPolicyWrapper)
    assert isinstance(first[2], WeightedPolicyWrapper)
    assert first[1].config == second[1].config
    assert first[2].config == second[2].config


def test_seeded_random_lineup_uses_reproducible_independent_rngs():
    left = build_eval_opponents(77, lineup="seeded_random")
    right = build_eval_opponents(77, lineup="seeded_random")

    assert all(isinstance(policy, RandomPolicy) for policy in left + right)
    assert [policy.rng.getstate() for policy in left] == [
        policy.rng.getstate() for policy in right
    ]