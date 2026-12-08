"""Fixed-seed BC agent evaluation against standard Taiwanese Mahjong bots."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.schemas import ActionType
from src.control.model_adapter import build_policy
from src.rules.game_result import GameResult, WinType
from src.rules.game_state import GameState, PlayerState, create_shuffled_wall
from src.rules.rule import RULESET_VERSION, RulesetConfig
from src.rules.weighted_policy import BOT_STYLE_PRESETS, BotStyleConfig, WeightedPolicyWrapper
from src.strategy.baseline import BaselinePolicy, RandomPolicy
from src.strategy.evaluation_game import play_round
from src.strategy.interfaces import Decision, LegalAction, LegalActions, Observation
from src.strategy.meld_policy import MeldShantenCalculator
from src.strategy.shanten import Taiwan16ShantenCalculator

SEAT_NAMES = ("east", "south", "west", "north")
EVAL_ENV_VERSION = "1.0.0"
STYLE_PARAMETER_NAMES = frozenset({
    "baseline_weight",
    "shanten_weight",
    "chi_bias",
    "pong_bias",
    "kong_bias",
    "honor_keep_weight",
    "safe_tile_weight",
})
CSV_FIELDS = (
    "agent",
    "lineup",
    "wall_seed",
    "agent_seat",
    "agent_seat_name",
    "dealer_seat",
    "outcome",
    "win_type",
    "agent_won",
    "agent_self_draw",
    "agent_deal_in",
    "agent_total_fans",
    "agent_score_delta",
    "draw_tenpai",
    "illegal_action_count",
    "agent_illegal_action_count",
    "opponents",
    "winner_seats",
    "loser_seat",
    "flow_reason",
    "error",
)


class Agent(Protocol):
    """Uniform agent contract: observe legal choices and return a Decision or action."""

    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision | LegalAction:
        ...


@dataclass(frozen=True)
class OpponentSpec:
    policy: str
    seed: int
    style: str | None = None


@dataclass(frozen=True)
class LineupSpec:
    name: str
    description: str
    opponents: tuple[OpponentSpec, ...]


@dataclass(frozen=True)
class EvalSuite:
    dealer_seat: int
    wall_seeds: tuple[int, ...]
    styles: dict[str, BotStyleConfig]
    lineups: tuple[LineupSpec, ...]


@dataclass
class GuardedAgent:
    agent: Agent
    seat: int
    label: str
    illegal_actions: list[dict[str, object]] = field(default_factory=list)

    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision:
        actions = tuple(legal_actions)
        if not actions:
            raise ValueError("legal_actions cannot be empty")

        returned = self.agent.decide(observation, actions)
        if isinstance(returned, Decision):
            decision = returned
            action = returned.action
        elif isinstance(returned, LegalAction):
            action = returned
            decision = Decision(returned, 0.0, "agent returned a LegalAction")
        else:
            action = returned
            decision = None

        if action in actions and decision is not None:
            return decision

        self.illegal_actions.append({
            "seat": self.seat,
            "agent": self.label,
            "requested": _action_dict(action),
            "legal_action_ids": [legal.id for legal in actions],
        })
        fallback = next(
            (legal for legal in actions if legal.action == ActionType.PASS),
            actions[0],
        )
        return Decision(
            fallback,
            0.0,
            "illegal action intercepted by evaluation harness",
        )


def _require_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _require_keys(
    value: dict[str, object],
    required: set[str],
    context: str,
) -> None:
    if set(value) != required:
        missing = sorted(required - set(value))
        unexpected = sorted(set(value) - required)
        raise ValueError(
            f"{context} has invalid keys (missing={missing}, unexpected={unexpected})"
        )


def load_eval_suite(path: str | Path) -> EvalSuite:
    suite_path = Path(path)
    try:
        raw = json.loads(suite_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid evaluation suite JSON: {error}") from error

    data = _require_object(raw, "evaluation suite")
    _require_keys(
        data,
        {"version", "dealer_seat", "wall_seeds", "weighted_styles", "opponent_lineups"},
        "evaluation suite",
    )
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("evaluation suite version must be 1")
    dealer = data["dealer_seat"]
    if type(dealer) is not int or dealer not in range(4):
        raise ValueError("dealer_seat must be an integer from 0 to 3")

    raw_seeds = data["wall_seeds"]
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ValueError("wall_seeds must be a non-empty array")
    if any(type(seed) is not int or seed < 0 for seed in raw_seeds):
        raise ValueError("wall_seeds must contain non-negative integers")
    if len(set(raw_seeds)) != len(raw_seeds):
        raise ValueError("wall_seeds must be unique")

    raw_styles = _require_object(data["weighted_styles"], "weighted_styles")
    if set(raw_styles) != set(BOT_STYLE_PRESETS):
        raise ValueError(
            "weighted_styles must define exactly: "
            + ", ".join(sorted(BOT_STYLE_PRESETS))
        )
    styles: dict[str, BotStyleConfig] = {}
    for name, raw_parameters in raw_styles.items():
        parameters = _require_object(raw_parameters, f"style {name!r}")
        _require_keys(parameters, set(STYLE_PARAMETER_NAMES), f"style {name!r}")
        try:
            style = BotStyleConfig(**parameters)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid parameters for style {name!r}: {error}") from error
        if style != BOT_STYLE_PRESETS[name]:
            raise ValueError(
                f"style {name!r} parameters do not match the implementation preset"
            )
        styles[name] = style

    raw_lineups = data["opponent_lineups"]
    if not isinstance(raw_lineups, list) or not raw_lineups:
        raise ValueError("opponent_lineups must be a non-empty array")
    lineups: list[LineupSpec] = []
    seen_names: set[str] = set()
    for index, raw_lineup in enumerate(raw_lineups):
        context = f"opponent_lineups[{index}]"
        lineup = _require_object(raw_lineup, context)
        _require_keys(lineup, {"name", "description", "opponents"}, context)
        name, description = lineup["name"], lineup["description"]
        if not isinstance(name, str) or not name.strip() or name in seen_names:
            raise ValueError(f"{context} name must be unique and non-empty")
        if not isinstance(description, str) or not description:
            raise ValueError(f"{context} description must be non-empty")
        seen_names.add(name)
        raw_opponents = lineup["opponents"]
        if not isinstance(raw_opponents, list) or len(raw_opponents) != 3:
            raise ValueError(f"{context} must define exactly three opponents")

        opponents: list[OpponentSpec] = []
        for opponent_index, raw_opponent in enumerate(raw_opponents):
            opponent_context = f"{context}.opponents[{opponent_index}]"
            opponent = _require_object(raw_opponent, opponent_context)
            policy = opponent.get("policy")
            expected_keys = (
                {"policy", "seed", "style"}
                if policy == "weighted"
                else {"policy", "seed"}
            )
            _require_keys(opponent, expected_keys, opponent_context)
            seed = opponent["seed"]
            if type(seed) is not int or seed < 0:
                raise ValueError(f"{opponent_context} seed must be non-negative")
            if policy not in {"baseline", "weighted", "random"}:
                raise ValueError(f"{opponent_context} has unknown policy {policy!r}")
            style_name = opponent.get("style")
            if policy == "weighted" and (
                not isinstance(style_name, str) or style_name not in styles
            ):
                raise ValueError(f"{opponent_context} has unknown weighted style")
            opponents.append(
                OpponentSpec(
                    policy=policy,
                    seed=seed,
                    style=style_name if isinstance(style_name, str) else None,
                )
            )
        lineups.append(LineupSpec(name, description, tuple(opponents)))

    return EvalSuite(dealer, tuple(raw_seeds), styles, tuple(lineups))


def _action_dict(action: object) -> dict[str, object] | str:
    if not isinstance(action, LegalAction):
        return repr(action)
    action_type = (
        action.action.value
        if isinstance(action.action, ActionType)
        else str(action.action)
    )
    return {
        "id": action.id,
        "action": action_type,
        "tile": action.tile,
        "tiles": list(action.tiles),
        "kong_type": action.kong_type,
    }


def _make_baseline() -> BaselinePolicy:
    return BaselinePolicy(Taiwan16ShantenCalculator())


def _make_opponent(
    spec: OpponentSpec,
    suite: EvalSuite,
    *,
    wall_seed: int,
    seat: int,
) -> Agent:
    # Configured seeds select a fresh, independent random stream for each game/seat.
    seed = spec.seed + wall_seed * 4 + seat
    if spec.policy == "baseline":
        return _make_baseline()
    if spec.policy == "random":
        return RandomPolicy(seed=seed)
    if spec.style is None:
        raise ValueError("weighted opponents require a style")
    return WeightedPolicyWrapper(suite.styles[spec.style], baseline=_make_baseline())


def _model_counters(agent: Agent) -> dict[str, int]:
    return {
        name: int(getattr(agent, name, 0))
        for name in ("model_decisions", "fallback_decisions", "timeouts")
    }


def _make_game_state(
    wall_seed: int,
    dealer_seat: int,
    config: RulesetConfig,
) -> GameState:
    state = GameState(
        game_id=f"eval_{wall_seed}",
        dealer=dealer_seat,
        players={seat: PlayerState(seat_id=seat) for seat in range(4)},
        wall=create_shuffled_wall(random.Random(wall_seed)),
    )
    state.deal(config)
    return state


def _is_tenpai(state: GameState, seat: int) -> bool:
    player = state.players[seat]
    return (
        MeldShantenCalculator(len(player.melds)).calculate(tuple(player.hand)) == 0
    )


def _winner_summaries(result: GameResult) -> list[dict[str, object]]:
    return [
        {
            "seat": seat,
            "total_fans": result.winner_fan_results[seat].total_fans,
            "fan_breakdown": [
                {"name": name, "fans": fans}
                for name, fans in result.winner_fan_results[seat].fan_details
            ],
        }
        for seat in result.winner_seats
    ]


def _game_row(
    *,
    agent_name: str,
    lineup: LineupSpec,
    wall_seed: int,
    agent_seat: int,
    dealer_seat: int,
    result: GameResult,
    state: GameState,
    guards: Sequence[GuardedAgent],
    model_counters_delta: dict[str, int],
) -> dict[str, object]:
    is_draw = result.win_type == WinType.DRAW
    agent_won = agent_seat in result.winner_seats
    agent_self_draw = agent_won and result.win_type == WinType.SELF_DRAW
    agent_deal_in = (
        result.win_type == WinType.DISCARD_WIN
        and result.loser_seat == agent_seat
    )
    agent_fans = (
        result.winner_fan_results[agent_seat].total_fans if agent_won else None
    )
    return {
        "agent": agent_name,
        "lineup": lineup.name,
        "wall_seed": wall_seed,
        "agent_seat": agent_seat,
        "agent_seat_name": SEAT_NAMES[agent_seat],
        "dealer_seat": dealer_seat,
        "outcome": (
            "draw" if is_draw else "win" if agent_won else "loss"
        ),
        "win_type": result.win_type.value,
        "agent_won": agent_won,
        "agent_self_draw": agent_self_draw,
        "agent_deal_in": agent_deal_in,
        "agent_total_fans": agent_fans,
        "agent_score_delta": result.score_delta[agent_seat],
        "draw_tenpai": _is_tenpai(state, agent_seat) if is_draw else None,
        "tenpai_by_seat": {
            str(seat): _is_tenpai(state, seat) if is_draw else None
            for seat in range(4)
        },
        "illegal_action_count": sum(
            len(guard.illegal_actions) for guard in guards
        ),
        "agent_illegal_action_count": len(
            guards[agent_seat].illegal_actions
        ),
        "illegal_actions": [
            item for guard in guards for item in guard.illegal_actions
        ],
        "opponents": [
            {
                "seat": (agent_seat + offset) % 4,
                "policy": spec.policy,
                "style": spec.style,
                "seed": spec.seed + wall_seed * 4 + (agent_seat + offset) % 4,
            }
            for offset, spec in enumerate(lineup.opponents, start=1)
        ],
        "winner_seats": list(result.winner_seats),
        "winners": _winner_summaries(result),
        "loser_seat": result.loser_seat,
        "flow_reason": "reserved_wall_exhausted" if is_draw else None,
        "wall_count_at_end": state.wall_count,
        "score_delta": {
            str(seat): result.score_delta[seat] for seat in range(4)
        },
        "final_scores": {
            str(seat): result.scores_dict[seat] for seat in range(4)
        },
        "model_counters_delta": model_counters_delta,
    }


def _new_row_error(
    agent_name: str,
    lineup: LineupSpec,
    wall_seed: int,
    agent_seat: int,
    dealer_seat: int,
    error: Exception,
    *,
    guards: Sequence[GuardedAgent] = (),
) -> dict[str, object]:
    illegal_actions = [
        item for guard in guards for item in guard.illegal_actions
    ]
    return {
        "agent": agent_name,
        "lineup": lineup.name,
        "wall_seed": wall_seed,
        "agent_seat": agent_seat,
        "agent_seat_name": SEAT_NAMES[agent_seat],
        "dealer_seat": dealer_seat,
        "outcome": "failed",
        "win_type": None,
        "agent_won": False,
        "agent_self_draw": False,
        "agent_deal_in": False,
        "agent_total_fans": None,
        "agent_score_delta": None,
        "draw_tenpai": None,
        "tenpai_by_seat": {},
        "illegal_action_count": len(illegal_actions),
        "agent_illegal_action_count": (
            len(guards[agent_seat].illegal_actions)
            if len(guards) == 4 else 0
        ),
        "illegal_actions": illegal_actions,
        "opponents": [],
        "winner_seats": [],
        "winners": [],
        "loser_seat": None,
        "flow_reason": None,
        "wall_count_at_end": None,
        "score_delta": {},
        "final_scores": {},
        "model_counters_delta": {},
        "error": f"{type(error).__name__}: {error}",
    }


def _summarize(rows: Sequence[dict[str, object]]) -> dict[str, int | float]:
    valid = [row for row in rows if row["outcome"] != "failed"]
    illegal_actions = sum(int(row["illegal_action_count"]) for row in rows)
    agent_illegal_actions = sum(
        int(row["agent_illegal_action_count"]) for row in rows
    )
    if not valid:
        return {
            "games": 0,
            "wins": 0,
            "self_draws": 0,
            "deal_ins": 0,
            "draws": 0,
            "draw_tenpai": 0,
            "draw_tenpai_rate": 0.0,
            "total_fans": 0,
            "mean_fans_per_win": 0.0,
            "mean_fans_per_game": 0.0,
            "total_score_delta": 0,
            "mean_score_delta": 0.0,
            "illegal_actions": illegal_actions,
            "agent_illegal_actions": agent_illegal_actions,
            "win_rate": 0.0,
            "self_draw_rate": 0.0,
            "deal_in_rate": 0.0,
        }

    wins = [row for row in valid if row["agent_won"]]
    draws = [row for row in valid if row["outcome"] == "draw"]
    tenpai_draws = sum(row["draw_tenpai"] is True for row in draws)
    total_fans = sum(int(row["agent_total_fans"] or 0) for row in wins)
    score = sum(int(row["agent_score_delta"]) for row in valid)
    games = len(valid)
    return {
        "games": games,
        "wins": len(wins),
        "self_draws": sum(bool(row["agent_self_draw"]) for row in valid),
        "deal_ins": sum(bool(row["agent_deal_in"]) for row in valid),
        "draws": len(draws),
        "draw_tenpai": tenpai_draws,
        "draw_tenpai_rate": tenpai_draws / len(draws) if draws else 0.0,
        "total_fans": total_fans,
        "mean_fans_per_win": total_fans / len(wins) if wins else 0.0,
        "mean_fans_per_game": total_fans / games,
        "total_score_delta": score,
        "mean_score_delta": score / games,
        "illegal_actions": illegal_actions,
        "agent_illegal_actions": agent_illegal_actions,
        "win_rate": len(wins) / games,
        "self_draw_rate": sum(bool(row["agent_self_draw"]) for row in valid) / games,
        "deal_in_rate": sum(bool(row["agent_deal_in"]) for row in valid) / games,
    }


def _report_metadata(
    *,
    agent_name: str,
    checkpoint_sha256: str | None,
    suite: EvalSuite,
    lineups: Sequence[LineupSpec],
    runs: Sequence[dict[str, object]],
    summary: dict[str, int | float],
    wall_seeds: Sequence[int],
    ruleset: RulesetConfig,
) -> dict[str, object]:
    model_fallback_count = sum(
        int(run["model_counters"]["fallback_decisions"])
        for run in runs
    )
    agent_illegal_action_interceptions = int(summary["agent_illegal_actions"])
    lineup_metadata = []
    for lineup in lineups:
        lineup_metadata.append({
            "name": lineup.name,
            "description": lineup.description,
            "opponents": [
                {
                    "policy": opponent.policy,
                    "style": opponent.style,
                    "seed": opponent.seed,
                    "style_parameters": (
                        asdict(suite.styles[opponent.style])
                        if opponent.style is not None
                        else None
                    ),
                }
                for opponent in lineup.opponents
            ],
        })

    return {
        "eval_env_version": EVAL_ENV_VERSION,
        "ruleset_version": ruleset.ruleset_version or RULESET_VERSION,
        "model_version": agent_name,
        "checkpoint_sha256": checkpoint_sha256,
        "wall_seeds": list(wall_seeds),
        "dealer_seat": suite.dealer_seat,
        "seat_rotation": list(range(4)),
        "opponent_seed_derivation": (
            "configured_seed + wall_seed * 4 + absolute_seat"
        ),
        "opponent_lineup": lineup_metadata,
        "completed_games": int(summary["games"]),
        "fallback_count": (
            model_fallback_count + agent_illegal_action_interceptions
        ),
        "model_fallback_count": model_fallback_count,
        "agent_illegal_action_interceptions": agent_illegal_action_interceptions,
        "illegal_action_interceptions": int(summary["illegal_actions"]),
        "wins": int(summary["wins"]),
        "win_rate": float(summary["win_rate"]),
        "self_draws": int(summary["self_draws"]),
        "self_draw_rate": float(summary["self_draw_rate"]),
        "deal_ins": int(summary["deal_ins"]),
        "deal_in_rate": float(summary["deal_in_rate"]),
        "draws": int(summary["draws"]),
        "draw_tenpai": int(summary["draw_tenpai"]),
        "draw_tenpai_rate": float(summary["draw_tenpai_rate"]),
        "mean_score_delta": float(summary["mean_score_delta"]),
    }


def _csv_row(row: dict[str, object]) -> dict[str, object]:
    return {
        field: (
            json.dumps(row.get(field), ensure_ascii=False, separators=(",", ":"))
            if field == "opponents"
            else row.get(field)
        )
        for field in CSV_FIELDS
    }


def run_evaluation(
    suite: EvalSuite,
    agent: Agent,
    *,
    agent_name: str = "BC-v1",
    lineups: Sequence[str] | None = None,
    wall_seeds: Sequence[int] | None = None,
    config: RulesetConfig | None = None,
    max_steps: int = 500,
    progress: bool = False,
) -> dict[str, object]:
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    selected_seeds = tuple(suite.wall_seeds if wall_seeds is None else wall_seeds)
    if not selected_seeds:
        raise ValueError("wall_seeds cannot be empty")
    if any(type(seed) is not int or seed < 0 for seed in selected_seeds):
        raise ValueError("wall seeds must be non-negative integers")
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("wall seeds must be unique")
    lineup_names = set(lineups) if lineups else {item.name for item in suite.lineups}
    unknown = lineup_names - {item.name for item in suite.lineups}
    if unknown:
        raise ValueError(f"unknown opponent lineups: {sorted(unknown)}")
    selected_lineups = [
        item for item in suite.lineups if item.name in lineup_names
    ]
    game_config = config or RulesetConfig()
    if game_config.hand_size != 16 or not game_config.rule_mechanics.auto_flower_replacement:
        raise ValueError("evaluation requires 16-tile hands and automatic flower replacement")

    runs: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    for lineup in selected_lineups:
        rows: list[dict[str, object]] = []
        for wall_seed in selected_seeds:
            for agent_seat in range(4):
                counters_before = _model_counters(agent)
                guards: list[GuardedAgent] = []
                try:
                    state = _make_game_state(
                        wall_seed, suite.dealer_seat, game_config,
                    )
                    agents: list[Agent] = [
                        _make_opponent(
                            lineup.opponents[(seat - agent_seat - 1) % 4],
                            suite,
                            wall_seed=wall_seed,
                            seat=seat,
                        )
                        if seat != agent_seat
                        else agent
                        for seat in range(4)
                    ]
                    guards = [
                        GuardedAgent(policy, seat, getattr(policy, "strategy_version", type(policy).__name__))
                        for seat, policy in enumerate(agents)
                    ]
                    result = play_round(state, guards, game_config, max_steps=max_steps)
                    counters_delta = {
                        name: current - counters_before.get(name, 0)
                        for name, current in _model_counters(agent).items()
                    }
                    row = _game_row(
                        agent_name=agent_name,
                        lineup=lineup,
                        wall_seed=wall_seed,
                        agent_seat=agent_seat,
                        dealer_seat=suite.dealer_seat,
                        result=result,
                        state=state,
                        guards=guards,
                        model_counters_delta=counters_delta,
                    )
                    row["model_counters_delta"] = counters_delta
                except Exception as error:
                    row = _new_row_error(
                        agent_name,
                        lineup,
                        wall_seed,
                        agent_seat,
                        suite.dealer_seat,
                        error,
                        guards=guards,
                    )
                    if agent is not None:
                        row["model_counters_delta"] = {
                            name: current - counters_before.get(name, 0)
                            for name, current in _model_counters(agent).items()
                        }
                rows.append(row)
                all_rows.append(row)
                if progress and len(rows) % 20 == 0:
                    print(
                        f"{agent_name}/{lineup.name}: {len(rows)}/"
                        f"{len(selected_seeds) * 4}",
                        flush=True,
                    )

        summary = _summarize(rows)
        model_counters = {
            name: sum(
                int(row.get("model_counters_delta", {}).get(name, 0))
                for row in rows
            )
            for name in ("model_decisions", "fallback_decisions", "timeouts")
        }
        seat_stats = {
            SEAT_NAMES[seat]: _summarize([
                row for row in rows if row["agent_seat"] == seat
            ])
            for seat in range(4)
        }
        runs.append({
            "name": lineup.name,
            "description": lineup.description,
            "planned_games": len(rows),
            "completed_games": summary["games"],
            "failed_games": len(rows) - summary["games"],
            "summary": summary,
            "model_counters": model_counters,
            "by_seat": seat_stats,
            "games": rows,
        })

    summary = _summarize(all_rows)
    return {
        "suite_version": 1,
        "agent": agent_name,
        "agent_strategy_version": getattr(agent, "strategy_version", type(agent).__name__),
        "config": {
            "dealer_seat": suite.dealer_seat,
            "wall_seeds": list(selected_seeds),
            "seat_rotation": list(range(4)),
            "ruleset": game_config.model_dump(),
            "max_steps": max_steps,
            "opponent_seed_derivation": "configured_seed + wall_seed * 4 + absolute_seat",
        },
        "planned_games": len(all_rows),
        "completed_games": summary["games"],
        "failed_games": len(all_rows) - summary["games"],
        "metadata": _report_metadata(
            agent_name=agent_name,
            checkpoint_sha256=getattr(agent, "checkpoint_sha256", None),
            suite=suite,
            lineups=selected_lineups,
            runs=runs,
            summary=summary,
            wall_seeds=selected_seeds,
            ruleset=game_config,
        ),
        "summary": summary,
        "opponent_lineups": runs,
        "games": all_rows,
    }


def create_agent(
    *,
    agent_kind: str,
    checkpoint: Path | None = None,
    model_version: str = "bc_v1",
    device: str = "cpu",
) -> Agent:
    if agent_kind == "baseline":
        if checkpoint is not None:
            raise ValueError("checkpoint is only valid when agent_kind='model'")
        return _make_baseline()
    if agent_kind != "model":
        raise ValueError("agent_kind must be 'baseline' or 'model'")
    if checkpoint is None:
        raise ValueError("a TorchScript checkpoint is required for model evaluation")
    return build_policy(
        "model",
        checkpoint=checkpoint,
        model_version=model_version,
        device=device,
    )


def _write_csv(path: Path, games: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_csv_row(row) for row in games)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="固定牌山、座位輪換的 BC Agent 對戰評測"
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=ROOT / "configs" / "eval_suite.json",
        help="固定種子與對手陣容 JSON",
    )
    parser.add_argument(
        "--agent",
        choices=("baseline", "model"),
        default="baseline",
        help="預設 baseline 為 Dummy/Sanity Check",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-version", default="bc_v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cycles", type=int, help="使用前 N 個固定 wall seeds")
    parser.add_argument(
        "--lineup",
        action="append",
        help="只執行指定對手陣容，可重複使用",
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--output", type=Path, help="JSON 報告路徑")
    parser.add_argument("--csv", type=Path, help="CSV 成績表路徑")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        suite = load_eval_suite(args.suite)
        if args.cycles is not None:
            if args.cycles < 1 or args.cycles > len(suite.wall_seeds):
                raise ValueError(
                    f"--cycles must be from 1 to {len(suite.wall_seeds)}"
                )
            seeds = suite.wall_seeds[:args.cycles]
        else:
            seeds = suite.wall_seeds
        if args.max_steps < 1:
            raise ValueError("--max-steps must be positive")
        if args.agent == "model" and args.checkpoint is None:
            raise ValueError("--checkpoint is required with --agent model")

        agent = create_agent(
            agent_kind=args.agent,
            checkpoint=args.checkpoint,
            model_version=args.model_version,
            device=args.device,
        )
        report = run_evaluation(
            suite,
            agent,
            agent_name=args.model_version if args.agent == "model" else "BaselinePolicy",
            lineups=args.lineup,
            wall_seeds=seeds,
            max_steps=args.max_steps,
            progress=True,
        )
        report["checkpoint"] = str(args.checkpoint) if args.checkpoint else None
        report["checkpoint_sha256"] = (
            getattr(agent, "checkpoint_sha256", None)
            if args.checkpoint else None
        )
        output = args.output or (
            ROOT / "reports"
            / f"{args.model_version}_{datetime.now():%Y%m%d_%H%M%S}.json"
        )
        csv_path = args.csv or output.with_suffix(".csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_csv(csv_path, report["games"])
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"完成 {report['completed_games']}/{report['planned_games']} 局")
    print(f"JSON: {output.resolve()}")
    print(f"CSV: {csv_path.resolve()}")
    return 0 if report["failed_games"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
