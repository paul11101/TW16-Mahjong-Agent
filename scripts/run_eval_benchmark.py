"""Compare model checkpoints with BaselinePolicy on fixed-wall seat rotations."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.schemas import ActionType
from src.control.model_adapter import build_policy
from src.rules.fan_calculator import FanCalculator
from src.rules.game_result import GameResult, WinType
from src.rules.game_state import GameState
from src.rules.rule import RulesetConfig
from src.strategy.baseline import BaselinePolicy
from src.strategy.evaluation_game import play_round
from src.strategy.evaluation_metrics import (
    EvaluationRecord,
    summarize_evaluation,
    summarize_seat_rotations,
    validate_round_scoring_consistency,
)
from src.strategy.evaluation_plan import EvaluationGame, build_evaluation_games, make_game_state
from src.strategy.interfaces import Decision, LegalAction, LegalActions, Observation, Strategy
from src.strategy.meld_policy import MeldShantenCalculator
from src.strategy.shanten import Taiwan16ShantenCalculator

DEFAULT_SEED_FILE = ROOT / "configs" / "eval_seeds_1000.json"
SEAT_NAMES = ("east", "south", "west", "north")


def load_wall_seeds(path: Path) -> tuple[int, ...]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid seed file JSON: {error}") from error
    if (
        not isinstance(config, dict)
        or type(config.get("version")) is not int
        or config["version"] != 1
    ):
        raise ValueError("seed file must be a version 1 JSON object")
    seeds = config.get("wall_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("wall_seeds must be a non-empty array")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("wall_seeds must contain non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("wall_seeds must be unique")
    return tuple(seeds)


def parse_model_spec(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise ValueError("model must use LABEL=CHECKPOINT format")
    return label.strip(), Path(raw_path.strip())


def _action_json(action: object) -> dict[str, object] | str:
    if not isinstance(action, LegalAction):
        return repr(action)
    kind = action.action.value if isinstance(action.action, ActionType) else str(action.action)
    return {
        "id": action.id,
        "action": kind,
        "tile": action.tile,
        "tiles": list(action.tiles),
        "kong_type": action.kong_type,
    }


class InterceptingPolicy:
    """Keep the game legal while preserving every rejected policy output."""

    def __init__(self, policy: Strategy, seat: int) -> None:
        self.policy = policy
        self.seat = seat
        self.interceptions: list[dict[str, object]] = []

    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        actions = tuple(legal_actions)
        if not actions:
            raise ValueError("legal_actions cannot be empty")
        decision = self.policy.decide(observation, actions)
        if isinstance(decision, Decision) and decision.action in actions:
            return decision

        rejected = decision.action if isinstance(decision, Decision) else decision
        self.interceptions.append({
            "seat": self.seat,
            "requested": _action_json(rejected),
            "legal_action_ids": [action.id for action in actions],
        })
        fallback = next(
            (action for action in actions if action.action == ActionType.PASS),
            actions[0],
        )
        return Decision(
            action=fallback,
            score=0.0,
            reason="illegal action intercepted by benchmark",
        )


def _model_counters(policy: Strategy | None) -> dict[str, int]:
    if policy is None:
        return {}
    return {
        name: int(getattr(policy, name, 0))
        for name in ("model_decisions", "fallback_decisions", "timeouts")
    }


def _is_open_meld(meld: object) -> bool:
    kind = ActionType(meld.meld_type)
    return kind in (ActionType.CHI, ActionType.PONG) or (
        kind == ActionType.KONG and meld.kong_type != "an"
    )


def _hand_is_tenpai(state: GameState, seat: int) -> bool:
    player = state.players[seat]
    return MeldShantenCalculator(len(player.melds)).calculate(
        tuple(player.hand)
    ) == 0


def _winner_report(
    state: GameState,
    result: GameResult,
    seat: int,
    config: RulesetConfig,
) -> dict[str, object]:
    player = state.players[seat]
    winning_tile = (
        state.last_discard.tile_id
        if result.win_type == WinType.DISCARD_WIN and state.last_discard is not None
        else None
    )
    winning_hand = list(player.hand)
    if winning_tile is not None:
        winning_hand.append(winning_tile)
    fans, details = FanCalculator().calculate(
        winning_hand,
        winner_seat=seat,
        dealer_seat=result.dealer_seat,
        lian_zhuang=result.lianzhuang_count,
        is_self_draw=result.win_type == WinType.SELF_DRAW,
        melds=player.melds,
        flowers=player.flowers,
        config=config,
    )
    return {
        "seat": seat,
        "total_fans": fans,
        "fan_breakdown": [{"name": name, "fans": value} for name, value in details],
        "scoring_patterns": [name for name, _ in details if name not in {
            "底台", "自摸", "莊家台", "連莊台",
        }],
        "winning_hand": winning_hand,
        "winning_tile": winning_tile,
        "melds": [
            {
                "type": ActionType(meld.meld_type).value,
                "tiles": list(meld.tiles),
                "kong_type": meld.kong_type,
            }
            for meld in player.melds
        ],
        "flowers": list(player.flowers),
    }


def _round_record(
    game: EvaluationGame,
    state: GameState,
    result: GameResult,
    policy_wrappers: Sequence[InterceptingPolicy],
    furiten_blocked: Counter[int],
    config: RulesetConfig,
) -> dict[str, object]:
    target_seat = game.agent_seat
    target_player = state.players[target_seat]
    has_open_meld = any(_is_open_meld(meld) for meld in target_player.melds)
    drawn = result.win_type == WinType.DRAW
    target_won = target_seat in result.winner_seats
    target_lost = (
        result.win_type == WinType.DISCARD_WIN
        and result.loser_seat == target_seat
    )
    tenpai = {
        str(seat): _hand_is_tenpai(state, seat) if drawn else None
        for seat in range(4)
    }
    return {
        "game": {
            "game_id": state.game_id,
            "wall_seed": game.wall_seed,
            "target_seat": target_seat,
            "target_seat_name": SEAT_NAMES[target_seat],
            "dealer_seat": result.dealer_seat,
            "lian_zhuang_count": result.lianzhuang_count,
        },
        "outcome": (
            "draw" if drawn else "win" if target_won else "loss"
        ),
        "win_type": result.win_type.value,
        "winner_seats": list(result.winner_seats),
        "loser_seat": result.loser_seat,
        "winners": [
            _winner_report(state, result, seat, config)
            for seat in result.winner_seats
        ],
        "flow_reason": "reserved_wall_exhausted" if drawn else None,
        "remaining_wall_tiles": state.wall_count if drawn else None,
        "score_delta": {str(seat): result.score_delta[seat] for seat in range(4)},
        "target_score_delta": result.score_delta[target_seat],
        "candidate_had_open_meld": has_open_meld,
        "target_deal_in": target_lost,
        "draw_tenpai_by_seat": tenpai,
        "furiten_win_blocked_by_seat": {
            str(seat): furiten_blocked[seat] for seat in range(4)
        },
        "target_furiten_win_blocked": furiten_blocked[target_seat],
        "illegal_action_interceptions": [
            interception
            for wrapper in policy_wrappers
            for interception in wrapper.interceptions
        ],
    }


def _rule_impact(rounds: Sequence[dict[str, object]]) -> dict[str, object]:
    draws = [row for row in rounds if row["win_type"] == WinType.DRAW.value]
    target_draw_tenpai = sum(
        row["draw_tenpai_by_seat"][str(row["game"]["target_seat"])] is True
        for row in draws
    )
    all_draw_seats = [
        is_tenpai
        for row in draws
        for is_tenpai in row["draw_tenpai_by_seat"].values()
    ]
    furiten_total = Counter()
    target_furiten_total = 0
    for row in rounds:
        furiten_total.update({
            int(seat): count
            for seat, count in row["furiten_win_blocked_by_seat"].items()
        })
        target_furiten_total += row["target_furiten_win_blocked"]
    lianzhuang_dealer_rounds = [
        row for row in rounds
        if row["game"]["lian_zhuang_count"] > 0
    ]
    lianzhuang_dealer_losses = sum(
        row["score_delta"][str(row["game"]["dealer_seat"])] < 0
        for row in lianzhuang_dealer_rounds
    )
    target_lianzhuang_rounds = [
        row for row in lianzhuang_dealer_rounds
        if row["game"]["target_seat"] == row["game"]["dealer_seat"]
    ]
    target_lianzhuang_losses = sum(
        row["target_score_delta"] < 0 for row in target_lianzhuang_rounds
    )
    open_meld_rounds = [
        row for row in rounds if row["candidate_had_open_meld"]
    ]
    post_meld_deal_ins = sum(row["target_deal_in"] for row in open_meld_rounds)
    draw_count = len(draws)
    return {
        "strict_pass_rule": {
            "missed_win_opportunities": sum(furiten_total.values()),
            "target_missed_win_opportunities": target_furiten_total,
            "by_seat": {str(seat): furiten_total[seat] for seat in range(4)},
        },
        "draw_tenpai": {
            "drawn_rounds": draw_count,
            "target_tenpai_draws": target_draw_tenpai,
            "target_tenpai_rate": (
                target_draw_tenpai / draw_count if draw_count else 0.0
            ),
            "all_player_seat_observations": len(all_draw_seats),
            "all_player_tenpai_rate": (
                sum(all_draw_seats) / len(all_draw_seats) if all_draw_seats else 0.0
            ),
        },
        "dealer_lianzhuang_losses": {
            "eligible_rounds": len(lianzhuang_dealer_rounds),
            "dealer_losses": lianzhuang_dealer_losses,
            "loss_rate": (
                lianzhuang_dealer_losses / len(lianzhuang_dealer_rounds)
                if lianzhuang_dealer_rounds else 0.0
            ),
            "target_dealer_eligible_rounds": len(target_lianzhuang_rounds),
            "target_dealer_losses": target_lianzhuang_losses,
            "target_dealer_loss_rate": (
                target_lianzhuang_losses / len(target_lianzhuang_rounds)
                if target_lianzhuang_rounds else 0.0
            ),
        },
        "meld_then_deal_in": {
            "open_meld_rounds": len(open_meld_rounds),
            "deal_ins_after_open_meld": post_meld_deal_ins,
            "deal_in_rate": (
                post_meld_deal_ins / len(open_meld_rounds)
                if open_meld_rounds else 0.0
            ),
        },
        "illegal_action_interceptions": sum(
            len(row["illegal_action_interceptions"]) for row in rounds
        ),
    }


def _run_lineup(
    label: str,
    candidate_policy: Strategy | None,
    games: Sequence[EvaluationGame],
    config: RulesetConfig,
    *,
    max_steps: int,
    progress: bool,
) -> dict[str, object]:
    records: list[EvaluationRecord] = []
    rounds: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    candidate_model_counters: dict[str, int] = {}

    for index, game in enumerate(games, start=1):
        try:
            state = make_game_state(game, config)
            raw_policies: list[Strategy] = [
                BaselinePolicy(Taiwan16ShantenCalculator()) for _ in range(4)
            ]
            if candidate_policy is not None:
                raw_policies[game.agent_seat] = candidate_policy
            wrappers = [
                InterceptingPolicy(policy, seat)
                for seat, policy in enumerate(raw_policies)
            ]
            counters_before = _model_counters(candidate_policy)
            furiten_blocked: Counter[int] = Counter()
            result = play_round(
                state,
                wrappers,
                config,
                max_steps=max_steps,
                on_furiten_win_blocked=lambda seat: furiten_blocked.update([seat]),
            )
            validate_round_scoring_consistency(state, result, config)
            record = EvaluationRecord(game, result)
            round_row = _round_record(
                game, state, result, wrappers, furiten_blocked, config,
            )
            counters_after = _model_counters(candidate_policy)
            round_row["model_counters"] = {
                name: counters_after.get(name, 0) - counters_before.get(name, 0)
                for name in counters_after
            }
            rounds.append(round_row)
            records.append(record)
        except Exception as error:
            errors.append({
                "game": {
                    "wall_seed": game.wall_seed,
                    "target_seat": game.agent_seat,
                },
                "error": f"{type(error).__name__}: {error}",
            })

        if progress and (index % 100 == 0 or index == len(games)):
            print(
                f"{label}: {index}/{len(games)}, "
                f"completed {len(records)}, failed {len(errors)}",
                flush=True,
            )

    complete = not errors and len(records) == len(games)
    return {
        "label": label,
        "planned_games": len(games),
        "completed_games": len(records),
        "failed_games": len(errors),
        "complete": complete,
        "summary": summarize_evaluation(records) if records else None,
        "seat_rotation": (
            summarize_seat_rotations(records) if complete else None
        ),
        "rule_impact": _rule_impact(rounds),
        "rounds": rounds,
        "errors": errors,
        "model": {
            "decisions": int(getattr(candidate_policy, "model_decisions", 0)),
            "fallback_decisions": int(getattr(candidate_policy, "fallback_decisions", 0)),
            "fallback_reasons": dict(getattr(candidate_policy, "fallback_reasons", {})),
            "timeouts": int(getattr(candidate_policy, "timeouts", 0)),
            "checkpoint_sha256": getattr(candidate_policy, "checkpoint_sha256", None),
        } if candidate_policy is not None else None,
    }


def run_benchmark(
    seeds: Sequence[int],
    model_specs: Sequence[tuple[str, Path]],
    *,
    config: RulesetConfig | None = None,
    max_steps: int = 500,
    progress: bool = False,
    device: str = "cpu",
) -> dict[str, object]:
    if not seeds:
        raise ValueError("seeds cannot be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if not model_specs:
        raise ValueError("at least one model checkpoint is required")
    labels = [label for label, _ in model_specs]
    if len(set(labels)) != len(labels):
        raise ValueError("model labels must be unique")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("model labels must be non-empty strings")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must contain non-negative integers")

    config = config or RulesetConfig()
    games = build_evaluation_games(seeds)
    baseline = _run_lineup(
        "BaselinePolicy",
        None,
        games,
        config,
        max_steps=max_steps,
        progress=progress,
    )
    model_runs = []
    for label, checkpoint in model_specs:
        policy = build_policy(
            "model",
            checkpoint=checkpoint,
            model_version=label,
            device=device,
        )
        model_run = _run_lineup(
            label,
            policy,
            games,
            config,
            max_steps=max_steps,
            progress=progress,
        )
        model_run["checkpoint"] = str(checkpoint)
        model_run["valid_model_run"] = bool(
            model_run["complete"]
            and model_run["model"]["decisions"] > 0
            and model_run["model"]["fallback_decisions"] == 0
            and model_run["rule_impact"]["illegal_action_interceptions"] == 0
        )
        model_runs.append(model_run)

    return {
        "scope": "fixed_wall_seed_model_benchmark",
        "seed_count": len(seeds),
        "game_count_per_run": len(games),
        "wall_seeds": list(seeds),
        "rules": config.model_dump(),
        "baseline": baseline,
        "models": model_runs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="以固定牌山與四方位輪換比較 VLOG-BC 模型和 BaselinePolicy"
    )
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--cycles", type=int, help="四方位輪換組數；每組 4 局（預設 250）")
    size.add_argument("--games", type=int, help="遊戲局數；必須是 4 的倍數（預設 1000）")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=CHECKPOINT",
        help="待比較的 TorchScript 模型，可重複指定 v1/v2",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = load_wall_seeds(args.seed_file)
        if args.games is not None:
            if args.games < 4 or args.games % 4:
                raise ValueError("--games must be a positive multiple of four")
            cycles = args.games // 4
        else:
            cycles = 250 if args.cycles is None else args.cycles
        if cycles < 1:
            raise ValueError("--cycles must be positive")
        if cycles > len(seeds):
            raise ValueError(
                f"requested {cycles} cycles but seed file contains only {len(seeds)} seeds"
            )
        if args.max_steps < 1:
            raise ValueError("--max-steps must be positive")
        model_specs = [parse_model_spec(value) for value in args.model]
        for label, checkpoint in model_specs:
            if not checkpoint.is_file():
                raise FileNotFoundError(f"model checkpoint not found for {label}: {checkpoint}")

        report = run_benchmark(
            seeds[:cycles],
            model_specs,
            max_steps=args.max_steps,
            progress=True,
            device=args.device,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or ROOT / "reports" / f"eval_benchmark_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"完成 {report['game_count_per_run']} 局/每個候選，"
        f"報告已儲存：{output.resolve()}"
    )
    return 0 if report["baseline"]["complete"] and all(
        run["complete"] for run in report["models"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
