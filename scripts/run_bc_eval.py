"""Run BC-agent evaluation using the modular opponent, arena, and metrics APIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.model_adapter import build_policy
from src.eval_arena import run_rotated_match
from src.eval_metrics import export_eval_report
from src.eval_opponents import build_eval_opponents
from src.strategy.baseline import BaselinePolicy
from src.strategy.shanten import Taiwan16ShantenCalculator

DEFAULT_SEEDS_PATH = ROOT / "configs" / "eval_seeds_1000.json"


def load_wall_seeds(path: str | Path, count: int | None = None) -> tuple[int, ...]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid seed file JSON: {error}") from error
    if not isinstance(data, dict) or set(data) != {"version", "wall_seeds"}:
        raise ValueError("seed file must contain only version and wall_seeds")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("seed file version must be 1")
    seeds = data["wall_seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("wall_seeds must be a non-empty list")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("wall seeds must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("wall seeds must be unique")
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("count must be a positive integer")
    if count is not None and count > len(seeds):
        raise ValueError(f"count cannot exceed available seeds ({len(seeds)})")
    return tuple(seeds if count is None else seeds[:count])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("baseline", "model"), default="baseline")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-version", default="BC-v1")
    parser.add_argument("--lineup", default="standard")
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEEDS_PATH)
    parser.add_argument(
        "--count",
        type=int,
        default=25,
        help="number of fixed wall seeds to use (each seed runs four seat rotations)",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "exports" / "bc_eval")
    parser.add_argument("--max-steps", type=int, default=500)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.agent == "model":
            if args.checkpoint is None:
                raise ValueError("--checkpoint is required when --agent=model")
            target_agent = build_policy(
                "model",
                checkpoint=args.checkpoint,
                model_version=args.model_version,
            )
        else:
            if args.checkpoint is not None:
                raise ValueError("--checkpoint is only valid when --agent=model")
            target_agent = BaselinePolicy(Taiwan16ShantenCalculator())
        if args.max_steps < 1:
            raise ValueError("--max-steps must be positive")

        seeds = load_wall_seeds(args.seed_file, args.count)
        results = []
        for seed in seeds:
            opponents = build_eval_opponents(seed, lineup=args.lineup)
            results.extend(
                run_rotated_match(
                    target_agent,
                    opponents,
                    seed,
                    max_steps=args.max_steps,
                )
            )
        json_path, csv_path = export_eval_report(
            results,
            args.output,
            metadata={
                "agent": args.model_version if args.agent == "model" else "dummy-baseline",
                "agent_type": args.agent,
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                "lineup": args.lineup,
                "wall_seeds": list(seeds),
                "rotations_per_seed": 4,
            },
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")
    print(f"Games: {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
