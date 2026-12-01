"""Run four-seat evaluations without changing the general evaluation runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from src.rules.rule import RulesetConfig
from .evaluation_game import play_round
from .evaluation_metrics import (
    EvaluationRecord,
    summarize_evaluation,
    summarize_seat_rotations,
    validate_round_scoring_consistency,
)
from .evaluation_plan import (
    DEFAULT_OPPONENTS,
    POLICY_NAMES,
    EvaluationGame,
    build_evaluation_games,
    make_game_state,
    make_table_policies,
)
from .interfaces import Strategy


def build_seat_rotation_games(
    wall_seeds: Sequence[int],
    *,
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
) -> tuple[EvaluationGame, ...]:
    """Build the existing fixed-dealer four-seat cycle for each wall seed."""
    seeds = tuple(wall_seeds)
    if not seeds:
        raise ValueError("wall_seeds cannot be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("wall_seeds must be unique")
    return build_evaluation_games(seeds, opponents=opponents)


def evaluate_seat_rotation(
    candidate: str,
    wall_seeds: Sequence[int],
    *,
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
    config: RulesetConfig | None = None,
    max_steps: int = 500,
    progress: bool = False,
    policy_factory: Callable[[EvaluationGame], Strategy] | None = None,
) -> dict[str, object]:
    """Run and score every seat for every seed; only complete cycles are summarized."""
    if candidate not in POLICY_NAMES and policy_factory is None:
        raise ValueError(f"unknown policy: {candidate}")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    games = build_seat_rotation_games(wall_seeds, opponents=opponents)
    config = config or RulesetConfig()
    records: list[EvaluationRecord] = []
    rounds: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for index, game in enumerate(games, start=1):
        try:
            state = make_game_state(game, config)
            policies = list(
                make_table_policies(
                    game,
                    candidate if candidate in POLICY_NAMES else "baseline_v1",
                )
            )
            if policy_factory is not None:
                policies[game.agent_seat] = policy_factory(game)

            result = play_round(state, policies, config, max_steps=max_steps)
            validate_round_scoring_consistency(state, result, config)
            record = EvaluationRecord(game, result)
            rounds.append({"game": asdict(game), "result": result.to_dict()})
            records.append(record)
        except Exception as error:
            errors.append({
                "game": asdict(game),
                "error": f"{type(error).__name__}: {error}",
            })

        if progress and (index % 25 == 0 or index == len(games)):
            print(
                f"{candidate}: {index}/{len(games)}, "
                f"completed {len(records)}, failed {len(errors)}",
                flush=True,
            )

    complete = not errors and len(records) == len(games)
    return {
        "candidate": candidate,
        "planned": len(games),
        "completed": len(records),
        "failed": len(errors),
        "complete": complete,
        "summary": summarize_evaluation(records) if records else None,
        "seat_rotations": summarize_seat_rotations(records) if complete else None,
        "rounds": rounds,
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="固定牌山四座位輪換評測")
    parser.add_argument("--candidate", choices=sorted(POLICY_NAMES), default="baseline_v1")
    parser.add_argument("--seed-count", type=int, default=25)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")
    if args.base_seed < 0:
        parser.error("--base-seed must be non-negative")

    report = evaluate_seat_rotation(
        args.candidate,
        range(args.base_seed, args.base_seed + args.seed_count),
        progress=True,
    )
    report["scope"] = "fixed_wall_seed_seat_rotation"
    report["rules"] = RulesetConfig().model_dump()
    output = args.output or (
        Path(__file__).resolve().parents[2]
        / "reports"
        / f"seat_rotation_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"結果已保存：{output.resolve()}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
