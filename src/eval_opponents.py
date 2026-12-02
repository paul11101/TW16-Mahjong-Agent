"""Factories for deterministic, fixed-configuration evaluation opponents."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.rules.weighted_policy import BOT_STYLE_PRESETS, BotStyleConfig, WeightedPolicyWrapper
from src.strategy.baseline import BaselinePolicy, RandomPolicy
from src.strategy.interfaces import Decision, LegalActions, Observation
from src.strategy.shanten import Taiwan16ShantenCalculator

DEFAULT_OPPONENTS_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "eval_opponents.json"
)
STYLE_FIELDS = {
    "baseline_weight",
    "shanten_weight",
    "chi_bias",
    "pong_bias",
    "kong_bias",
    "honor_keep_weight",
    "safe_tile_weight",
}


class OpponentPolicy(Protocol):
    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision:
        ...


@dataclass(frozen=True)
class OpponentSpec:
    policy: str
    seed_offset: int
    style: str | None = None


@dataclass(frozen=True)
class OpponentLineup:
    name: str
    description: str
    opponents: tuple[OpponentSpec, OpponentSpec, OpponentSpec]


@dataclass(frozen=True)
class OpponentConfig:
    default_lineup: str
    styles: dict[str, BotStyleConfig]
    lineups: dict[str, OpponentLineup]


def _object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _keys(data: dict[str, object], required: set[str], context: str) -> None:
    if set(data) != required:
        missing = sorted(required - set(data))
        unexpected = sorted(set(data) - required)
        raise ValueError(
            f"{context} has invalid keys (missing={missing}, unexpected={unexpected})"
        )


def load_opponent_config(
    path: str | Path = DEFAULT_OPPONENTS_CONFIG,
) -> OpponentConfig:
    try:
        data = _object(
            json.loads(Path(path).read_text(encoding="utf-8")),
            "opponent config",
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid opponent config JSON: {error}") from error

    _keys(
        data,
        {"version", "default_lineup", "weighted_styles", "lineups"},
        "opponent config",
    )
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("opponent config version must be 1")

    raw_styles = _object(data["weighted_styles"], "weighted_styles")
    if set(raw_styles) != set(BOT_STYLE_PRESETS):
        raise ValueError(
            "weighted_styles must define exactly: "
            + ", ".join(sorted(BOT_STYLE_PRESETS))
        )
    styles: dict[str, BotStyleConfig] = {}
    for name, raw_style in raw_styles.items():
        style_data = _object(raw_style, f"style {name!r}")
        _keys(style_data, STYLE_FIELDS, f"style {name!r}")
        try:
            style = BotStyleConfig(**style_data)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid style {name!r}: {error}") from error
        if style != BOT_STYLE_PRESETS[name]:
            raise ValueError(
                f"style {name!r} parameters do not match the policy preset"
            )
        styles[name] = style

    raw_lineups = _object(data["lineups"], "lineups")
    if not raw_lineups:
        raise ValueError("lineups cannot be empty")
    lineups: dict[str, OpponentLineup] = {}
    for name, raw_lineup in raw_lineups.items():
        if not isinstance(name, str) or not name:
            raise ValueError("lineup names must be non-empty strings")
        lineup = _object(raw_lineup, f"lineup {name!r}")
        _keys(lineup, {"description", "opponents"}, f"lineup {name!r}")
        description = lineup["description"]
        if not isinstance(description, str) or not description:
            raise ValueError(f"lineup {name!r} description must be non-empty")
        raw_opponents = lineup["opponents"]
        if not isinstance(raw_opponents, list) or len(raw_opponents) != 3:
            raise ValueError(f"lineup {name!r} must define exactly three opponents")

        specs: list[OpponentSpec] = []
        for index, raw_spec in enumerate(raw_opponents):
            context = f"lineup {name!r} opponent {index}"
            spec = _object(raw_spec, context)
            policy = spec.get("policy")
            required = (
                {"policy", "style", "seed_offset"}
                if policy == "weighted"
                else {"policy", "seed_offset"}
            )
            _keys(spec, required, context)
            if policy not in {"baseline", "weighted", "random"}:
                raise ValueError(f"{context} has an unknown policy")
            seed_offset = spec["seed_offset"]
            if type(seed_offset) is not int or seed_offset < 0:
                raise ValueError(f"{context} seed_offset must be non-negative")
            style = spec.get("style")
            if policy == "weighted" and (
                not isinstance(style, str) or style not in styles
            ):
                raise ValueError(f"{context} has an unknown weighted style")
            specs.append(
                OpponentSpec(
                    policy=policy,
                    seed_offset=seed_offset,
                    style=style if isinstance(style, str) else None,
                )
            )
        if len({spec.seed_offset for spec in specs}) != len(specs):
            raise ValueError(f"lineup {name!r} seed offsets must be unique")
        lineups[name] = OpponentLineup(
            name,
            description,
            (specs[0], specs[1], specs[2]),
        )

    default_lineup = data["default_lineup"]
    if not isinstance(default_lineup, str) or default_lineup not in lineups:
        raise ValueError("default_lineup must name a configured lineup")
    return OpponentConfig(default_lineup, styles, lineups)


def build_eval_opponents(
    seed: int,
    *,
    lineup: str | None = None,
    config_path: str | Path = DEFAULT_OPPONENTS_CONFIG,
) -> tuple[OpponentPolicy, OpponentPolicy, OpponentPolicy]:
    """Create three fresh opponents; random policies use independent fixed seeds."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    config = load_opponent_config(config_path)
    lineup_name = config.default_lineup if lineup is None else lineup
    try:
        selected = config.lineups[lineup_name]
    except KeyError as error:
        raise ValueError(f"unknown opponent lineup: {lineup_name}") from error

    opponents: list[OpponentPolicy] = []
    for spec in selected.opponents:
        opponent_seed = seed + spec.seed_offset
        if spec.policy == "baseline":
            policy: OpponentPolicy = BaselinePolicy(Taiwan16ShantenCalculator())
        elif spec.policy == "random":
            policy = RandomPolicy(seed=opponent_seed)
        else:
            if spec.style is None:
                raise ValueError("weighted opponent is missing a style")
            policy = WeightedPolicyWrapper(
                config.styles[spec.style],
                baseline=BaselinePolicy(Taiwan16ShantenCalculator()),
            )
        opponents.append(policy)
    return opponents[0], opponents[1], opponents[2]


def get_eval_opponents(
    seed: int,
    *,
    lineup: str | None = None,
    config_path: str | Path = DEFAULT_OPPONENTS_CONFIG,
) -> tuple[OpponentPolicy, OpponentPolicy, OpponentPolicy]:
    """Readable alias for callers that prefer get-style factory naming."""
    return build_eval_opponents(seed, lineup=lineup, config_path=config_path)