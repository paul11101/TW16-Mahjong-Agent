"""Load deterministic opponent lineups for model evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from src.rules.weighted_policy import (
    BOT_STYLE_PRESETS,
    BotStyleConfig,
    WeightedPolicyWrapper,
)
from src.strategy.baseline import BaselinePolicy

SEAT_NAMES = ("east", "south", "west", "north")
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "eval_opponents.json"
)

Policy = BaselinePolicy | WeightedPolicyWrapper


@dataclass(frozen=True)
class EvalOpponentSpec:
    seat: str
    policy: str
    style: str | None = None
    parameters: BotStyleConfig | None = None


@dataclass(frozen=True)
class EvalOpponentProfile:
    name: str
    candidate_seat: str
    opponents: tuple[EvalOpponentSpec, ...]


@dataclass(frozen=True)
class EvalOpponentConfig:
    game_seeds: tuple[int, ...]
    profiles: Mapping[str, EvalOpponentProfile]

    def create_policies(
        self,
        profile_name: str,
    ) -> tuple[Policy | None, Policy | None, Policy | None, Policy | None]:
        """Return seat-ordered policies, with None marking the candidate seat."""
        try:
            profile = self.profiles[profile_name]
        except KeyError as error:
            raise ValueError(f"unknown evaluation profile: {profile_name}") from error

        policies: list[Policy | None] = [None, None, None, None]
        for opponent in profile.opponents:
            seat_index = SEAT_NAMES.index(opponent.seat)
            if opponent.policy == "baseline":
                policies[seat_index] = BaselinePolicy()
            elif opponent.policy == "weighted" and opponent.parameters is not None:
                policies[seat_index] = WeightedPolicyWrapper(opponent.parameters)
            else:
                raise ValueError(f"invalid opponent policy configuration: {opponent}")

        return policies[0], policies[1], policies[2], policies[3]


def _require_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _require_keys(
    value: Mapping[str, object],
    required: set[str],
    context: str,
) -> None:
    actual = set(value)
    if actual != required:
        missing = sorted(required - actual)
        unexpected = sorted(actual - required)
        raise ValueError(
            f"{context} has invalid keys (missing={missing}, unexpected={unexpected})"
        )


def _require_nonnegative_int(value: object, context: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{context} must be a non-negative integer")
    return value


def _load_profile(name: str, raw_profile: object) -> EvalOpponentProfile:
    profile = _require_object(raw_profile, f"profile {name!r}")
    _require_keys(profile, {"candidate_seat", "opponents"}, f"profile {name!r}")

    candidate_seat = profile["candidate_seat"]
    if candidate_seat not in SEAT_NAMES:
        raise ValueError(f"profile {name!r} has an invalid candidate_seat")

    raw_opponents = profile["opponents"]
    if not isinstance(raw_opponents, list):
        raise ValueError(f"profile {name!r} opponents must be a JSON array")

    opponents: list[EvalOpponentSpec] = []
    seen_seats = {candidate_seat}
    for index, raw_opponent in enumerate(raw_opponents):
        context = f"profile {name!r} opponent {index}"
        opponent = _require_object(raw_opponent, context)
        seat = opponent.get("seat")
        if not isinstance(seat, str) or seat not in SEAT_NAMES:
            raise ValueError(f"{context} has an invalid seat")
        policy = opponent.get("policy")
        if policy == "baseline":
            _require_keys(opponent, {"seat", "policy"}, context)
            spec = EvalOpponentSpec(
                seat=seat,
                policy="baseline",
            )
        elif policy == "weighted":
            _require_keys(
                opponent,
                {"seat", "policy", "style", "parameters"},
                context,
            )
            style = opponent["style"]
            if not isinstance(style, str) or style not in BOT_STYLE_PRESETS:
                raise ValueError(f"{context} has an unknown weighted style")
            raw_parameters = _require_object(
                opponent["parameters"], f"{context} parameters"
            )
            parameter_names = {
                "baseline_weight",
                "shanten_weight",
                "chi_bias",
                "pong_bias",
                "kong_bias",
                "honor_keep_weight",
                "safe_tile_weight",
            }
            _require_keys(raw_parameters, parameter_names, f"{context} parameters")
            try:
                parameters = BotStyleConfig(**raw_parameters)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{context} has invalid behavior parameters: {error}") from error
            if parameters != BOT_STYLE_PRESETS[style]:
                raise ValueError(f"{context} parameters do not match style {style!r}")
            spec = EvalOpponentSpec(
                seat=seat,
                policy="weighted",
                style=style,
                parameters=parameters,
            )
        else:
            raise ValueError(f"{context} policy must be 'baseline' or 'weighted'")

        if spec.seat in seen_seats:
            raise ValueError(f"profile {name!r} has duplicate or candidate seat {spec.seat!r}")
        seen_seats.add(spec.seat)
        opponents.append(spec)

    if seen_seats != set(SEAT_NAMES):
        missing_seats = sorted(set(SEAT_NAMES) - seen_seats)
        raise ValueError(f"profile {name!r} is missing opponent seats: {missing_seats}")

    return EvalOpponentProfile(
        name=name,
        candidate_seat=candidate_seat,
        opponents=tuple(opponents),
    )


def load_eval_opponents(
    path: str | Path | None = None,
) -> EvalOpponentConfig:
    """Load and validate fixed evaluation seeds, seats, and opponent behavior."""
    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid evaluation config JSON in {config_path}: {error}") from error

    config = _require_object(raw_config, "evaluation config")
    _require_keys(config, {"version", "game_seeds", "profiles"}, "evaluation config")
    if config["version"] != 1 or type(config["version"]) is not int:
        raise ValueError("evaluation config version must be 1")

    raw_seeds = _require_object(config["game_seeds"], "game_seeds")
    _require_keys(raw_seeds, {"start", "count"}, "game_seeds")
    seed_start = _require_nonnegative_int(raw_seeds["start"], "game_seeds.start")
    seed_count = _require_nonnegative_int(raw_seeds["count"], "game_seeds.count")
    if seed_count == 0:
        raise ValueError("game_seeds.count must be positive")
    game_seeds = tuple(range(seed_start, seed_start + seed_count))

    raw_profiles = _require_object(config["profiles"], "profiles")
    if not raw_profiles:
        raise ValueError("profiles cannot be empty")
    profiles = {
        name: _load_profile(name, profile)
        for name, profile in raw_profiles.items()
        if isinstance(name, str) and name
    }
    if len(profiles) != len(raw_profiles):
        raise ValueError("profile names must be non-empty strings")

    return EvalOpponentConfig(
        game_seeds=game_seeds,
        profiles=MappingProxyType(profiles),
    )
