"""Validate exported decision JSONL before using it as VLOG-BC data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import uuid
from collections import Counter
from dataclasses import dataclass, fields, replace
from math import ceil
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.schemas import ActionType
from src.rules.opponent_pool import SEAT_NAMES
from src.rules.rule import RULESET_VERSION
from src.strategy.encoder import encode_observation
from src.strategy.feature_spec import FEATURE_SIZE
from src.strategy.interfaces import Observation
from src.strategy.data_generation_version import DATA_GEN_VERSION
from src.strategy.ruleset_validation import validate_ruleset_version
from src.rules.weighted_policy import BOT_STYLE_PRESETS

DEFAULT_TEACHER_VERSION = "baseline_style_wrapper_v1"
DEFAULT_TOP_UP_GAME_ESTIMATE = 100

RECORD_FIELDS = {
    "data_gen_version",
    "game_id",
    "decision_id",
    "base_seed",
    "bot_style",
    "game_metadata",
    "observation",
    "legal_actions",
    "action",
    "ruleset_version",
    "strategy_version",
}
OBSERVATION_FIELDS = {field.name for field in fields(Observation)}
ACTION_FIELDS = {"id", "action", "tile", "tiles", "kong_type"}
GAME_METADATA_FIELDS = {"seat_names", "bot_styles", "terminal"}
TERMINAL_FIELDS = {"completed", "decision_count", "result"}
RESULT_FIELDS = {
    "round_number",
    "round_label",
    "round_wind",
    "dealer_seat",
    "lianzhuang_count",
    "winner_seats",
    "loser_seat",
    "win_type",
    "total_fans",
    "fan_details",
    "winner_fan_results",
    "score_delta",
    "scores_dict",
}

SUGGESTIONS = {
    "action": "在 exporter 中以同一個 legal_actions 物件序列化選擇結果，並只輸出合法候選。",
    "observation": "只輸出 Observation schema 欄位；勿加入牌牆、他家手牌或其他私有狀態。",
    "sequence": "保留每局所有決策並依序輸出 decision_id；最後一筆附上完整結算摘要。",
    "result": "在 play_round 完成後序列化 GameResult.to_dict()，確認四家分數與勝負資料完整。",
    "format": "請依指定 JSON 型別／欄位輸出，並以 UTF-8 編碼寫入 JSONL。",
    "ruleset": "請使用目前 RulesetConfig 的凍結版本重新產生資料，不可混用不同規則版本。",
    "data_generation": "請確認資料由相同 DATA_GEN_VERSION 的 exporter 產生，再重新驗證完整資料集。",
}


@dataclass(frozen=True)
class ValidationIssue:
    line: int | None
    game_id: str | None
    category: str
    message: str
    recommendation: str


@dataclass(frozen=True)
class ValidationReport:
    records: int
    games: int
    error_count: int
    issues: tuple[ValidationIssue, ...]
    complete_games: int = 0
    effective_decisions: int = 0
    duplicate_decisions: int = 0
    complete_game_ids: tuple[str, ...] = ()
    complete_game_seeds: tuple[int, ...] = ()
    complete_game_decision_counts: tuple[int, ...] = ()
    complete_game_teacher_versions: tuple[str, ...] = ()
    observed_seeds: tuple[int, ...] = ()
    observed_game_ids: tuple[str, ...] = ()
    observed_game_seeds: tuple[tuple[str, int], ...] = ()
    reserved_seed_overlaps: tuple[int, ...] = ()
    measured_decisions_per_hour: float | None = None
    target_decisions: int = 1_000_000

    @property
    def valid(self) -> bool:
        return self.error_count == 0

    @property
    def remaining_decisions(self) -> int:
        return max(0, self.target_decisions - self.effective_decisions)

    @property
    def effective_decisions_per_hour(self) -> float | None:
        return self.measured_decisions_per_hour

    @property
    def estimated_remaining_hours(self) -> float | None:
        if self.effective_decisions_per_hour is None:
            return None
        return self.remaining_decisions / self.effective_decisions_per_hour


@dataclass(frozen=True)
class ReplayVerificationIssue:
    shard: Path
    game_id: str
    seed: int
    step: int
    category: str
    message: str
    expected: object = None
    actual: object = None


@dataclass(frozen=True)
class ReplayVerificationReport:
    sampled_games: int
    verified_games: int
    issues: tuple[ReplayVerificationIssue, ...]

    @property
    def quarantined_files(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(issue.shard for issue in self.issues))


class RecordError(ValueError):
    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


def _require(condition: bool, category: str, message: str) -> None:
    if not condition:
        raise RecordError(category, message)


def _integer(value: object, *, minimum: int, maximum: int | None = None) -> bool:
    return (
        type(value) is int
        and value >= minimum
        and (maximum is None or value <= maximum)
    )


def _tile_list(value: object, *, minimum: int, maximum: int, label: str) -> list[int]:
    _require(isinstance(value, list), "observation", f"{label} must be a list")
    _require(
        all(_integer(tile, minimum=minimum, maximum=maximum) for tile in value),
        "observation",
        f"{label} contains an invalid tile id",
    )
    return value


def _validate_observation(data: object) -> tuple[Observation, int]:
    _require(isinstance(data, dict), "observation", "observation must be an object")
    missing = OBSERVATION_FIELDS - data.keys()
    extra = data.keys() - OBSERVATION_FIELDS
    _require(not missing, "observation", f"missing fields: {sorted(missing)}")
    _require(not extra, "observation", f"unexpected fields: {sorted(extra)}")

    hand = _tile_list(data["hand"], minimum=0, maximum=33, label="hand")
    _require(len(hand) <= 17, "observation", "hand has more than 17 tiles")

    discards_data = data["discards"]
    melds_data = data["melds"]
    flowers_data = data["flowers"]
    for label, groups in (
        ("discards", discards_data),
        ("melds", melds_data),
        ("flowers", flowers_data),
    ):
        _require(
            isinstance(groups, list) and len(groups) == 4,
            "observation",
            f"{label} must contain exactly four seat lists",
        )

    discards = tuple(
        tuple(_tile_list(group, minimum=0, maximum=33, label=f"discards[{seat}]"))
        for seat, group in enumerate(discards_data)
    )
    melds_by_seat = []
    for seat, seat_melds in enumerate(melds_data):
        _require(
            isinstance(seat_melds, list),
            "observation",
            f"melds[{seat}] must be a list",
        )
        melds = []
        for meld_index, meld in enumerate(seat_melds):
            tiles = _tile_list(
                meld,
                minimum=0,
                maximum=33,
                label=f"melds[{seat}][{meld_index}]",
            )
            _require(
                len(tiles) in (3, 4),
                "observation",
                "each meld must contain three or four tiles",
            )
            melds.append(tuple(tiles))
        melds_by_seat.append(tuple(melds))

    flowers = tuple(
        tuple(_tile_list(group, minimum=34, maximum=41, label=f"flowers[{seat}]"))
        for seat, group in enumerate(flowers_data)
    )
    for field in ("current_player", "seat", "round_wind", "seat_wind"):
        _require(
            _integer(data[field], minimum=0, maximum=3),
            "observation",
            f"{field} must be an integer from 0 to 3",
        )
    _require(
        _integer(data["remaining_tiles"], minimum=0, maximum=144),
        "observation",
        "remaining_tiles must be an integer from 0 to 144",
    )
    _require(
        _integer(data["reserved_wall_tiles"], minimum=0, maximum=144),
        "observation",
        "reserved_wall_tiles must be an integer from 0 to 144",
    )

    observation = Observation(
        hand=tuple(hand),
        discards=discards,
        melds=tuple(melds_by_seat),
        flowers=flowers,
        current_player=data["current_player"],
        seat=data["seat"],
        remaining_tiles=data["remaining_tiles"],
        reserved_wall_tiles=data["reserved_wall_tiles"],
        round_wind=data["round_wind"],
        seat_wind=data["seat_wind"],
    )
    encoded = encode_observation(observation)
    _require(
        FEATURE_SIZE == 555 and len(encoded) == FEATURE_SIZE,
        "observation",
        f"encoded observation must have the frozen 555 features; got {len(encoded)}",
    )
    return observation, len(encoded)


def _validate_action(action: object, *, label: str) -> None:
    _require(isinstance(action, dict), "action", f"{label} must be an object")
    _require(
        action.keys() == ACTION_FIELDS,
        "action",
        f"{label} fields must be exactly {sorted(ACTION_FIELDS)}",
    )
    _require(
        isinstance(action["id"], str) and bool(action["id"].strip()),
        "action",
        f"{label}.id must be a non-empty string",
    )
    _require(
        action["action"] in {item.value for item in ActionType},
        "action",
        f"{label}.action is not a supported action type",
    )
    tile = action["tile"]
    _require(
        tile is None or _integer(tile, minimum=0, maximum=33),
        "action",
        f"{label}.tile must be null or a tile id from 0 to 33",
    )
    _tile_list(action["tiles"], minimum=0, maximum=33, label=f"{label}.tiles")
    _require(
        action["kong_type"] is None
        or action["kong_type"] in {"ming", "an", "jia"},
        "action",
        f"{label}.kong_type is invalid",
    )


def _validate_record(record: object) -> tuple[str, int, dict[str, Any], dict[str, Any]]:
    _require(isinstance(record, dict), "format", "each JSONL record must be an object")
    missing = RECORD_FIELDS - record.keys()
    extra = record.keys() - RECORD_FIELDS
    _require(not missing, "format", f"missing fields: {sorted(missing)}")
    _require(not extra, "format", f"unexpected fields: {sorted(extra)}")
    _require(
        record["data_gen_version"] == DATA_GEN_VERSION,
        "data_generation",
        (
            f"data_gen_version mismatch: expected {DATA_GEN_VERSION}, "
            f"found {record['data_gen_version']!r}"
        ),
    )
    _require(
        isinstance(record["game_id"], str) and bool(record["game_id"].strip()),
        "format",
        "game_id must be a non-empty string",
    )
    _require(
        isinstance(record["decision_id"], str)
        and record["decision_id"].isdigit(),
        "sequence",
        "decision_id must be a non-negative integer string",
    )
    _require(_integer(record["base_seed"], minimum=0), "format", "base_seed is invalid")
    try:
        validate_ruleset_version(record["ruleset_version"])
    except ValueError as error:
        raise RecordError("ruleset", str(error)) from error
    _require(
        isinstance(record["strategy_version"], str)
        and bool(record["strategy_version"].strip()),
        "format",
        "strategy_version must be a non-empty string",
    )

    observation, _ = _validate_observation(record["observation"])
    seat = observation.seat
    _require(
        isinstance(record["bot_style"], str)
        and record["bot_style"] in BOT_STYLE_PRESETS,
        "format",
        "bot_style is not a known weighted Bot style",
    )
    metadata = record["game_metadata"]
    _require(isinstance(metadata, dict), "sequence", "game_metadata must be an object")
    extra_metadata = metadata.keys() - GAME_METADATA_FIELDS
    _require(
        not extra_metadata,
        "format",
        f"unexpected game_metadata fields: {sorted(extra_metadata)}",
    )
    _require(
        metadata.get("seat_names") == list(SEAT_NAMES),
        "sequence",
        "game_metadata.seat_names must be east, south, west, north",
    )
    bot_styles = metadata.get("bot_styles")
    _require(
        isinstance(bot_styles, list)
        and len(bot_styles) == 4
        and all(style in BOT_STYLE_PRESETS for style in bot_styles),
        "sequence",
        "game_metadata.bot_styles must name four known styles",
    )
    _require(
        record["bot_style"] == bot_styles[seat],
        "sequence",
        "bot_style does not match the recorded seat lineup",
    )

    legal_actions = record["legal_actions"]
    _require(
        isinstance(legal_actions, list) and bool(legal_actions),
        "action",
        "legal_actions must be a non-empty list",
    )
    for index, legal_action in enumerate(legal_actions):
        _validate_action(legal_action, label=f"legal_actions[{index}]")
    action_ids = [item["id"] for item in legal_actions]
    _require(
        len(action_ids) == len(set(action_ids)),
        "action",
        "legal_actions contains duplicate action ids",
    )
    action = record["action"]
    _validate_action(action, label="action")
    _require(
        action in legal_actions,
        "action",
        "chosen action is not exactly present in legal_actions",
    )

    terminal = metadata.get("terminal")
    if terminal is not None:
        _require(isinstance(terminal, dict), "result", "terminal must be an object")
        _require(
            terminal.keys() == TERMINAL_FIELDS,
            "result",
            f"terminal fields must be exactly {sorted(TERMINAL_FIELDS)}",
        )
    return record["game_id"], seat, metadata, record


def _validate_result(result: object) -> None:
    _require(isinstance(result, dict), "result", "terminal result must be an object")
    _require(
        result.keys() == RESULT_FIELDS,
        "result",
        f"result fields must be exactly {sorted(RESULT_FIELDS)}",
    )
    _require(_integer(result["round_number"], minimum=1), "result", "round_number is invalid")
    wind = result["round_wind"]
    dealer = result["dealer_seat"]
    _require(_integer(wind, minimum=0, maximum=3), "result", "round_wind is invalid")
    _require(_integer(dealer, minimum=0, maximum=3), "result", "dealer_seat is invalid")
    _require(
        _integer(result["lianzhuang_count"], minimum=0),
        "result",
        "lianzhuang_count is invalid",
    )
    wind_names = ("東", "南", "西", "北")
    expected_label = f"{wind_names[wind]}風場第 {result['round_number']} 局"
    _require(result["round_label"] == expected_label, "result", "round_label is inconsistent")

    win_type = result["win_type"]
    _require(
        win_type in {"self_draw", "discard_win", "draw"},
        "result",
        "win_type is invalid",
    )
    winners = result["winner_seats"]
    _require(
        isinstance(winners, list)
        and all(_integer(seat, minimum=0, maximum=3) for seat in winners)
        and len(winners) == len(set(winners)),
        "result",
        "winner_seats must contain unique seats from 0 to 3",
    )
    loser = result["loser_seat"]
    if win_type == "draw":
        _require(not winners and loser is None, "result", "draw cannot include winners or a loser")
    elif win_type == "self_draw":
        _require(bool(winners) and loser is None, "result", "self-draw winner data is incomplete")
    else:
        _require(
            bool(winners)
            and _integer(loser, minimum=0, maximum=3)
            and loser not in winners,
            "result",
            "discard-win loser/winner data is invalid",
        )

    for field in ("score_delta", "scores_dict"):
        scores = result[field]
        _require(
            isinstance(scores, dict)
            and set(scores) == {"0", "1", "2", "3"}
            and all(_integer(value, minimum=-1_000_000) for value in scores.values()),
            "result",
            f"{field} must contain integer values for all four seats",
        )
    deltas = result["score_delta"]
    scores = result["scores_dict"]
    _require(sum(deltas.values()) == 0, "result", "score_delta must be zero-sum")
    starting_scores = {scores[seat] - deltas[seat] for seat in scores}
    _require(
        len(starting_scores) == 1 and next(iter(starting_scores)) == 20_000,
        "result",
        "scores_dict and score_delta do not reconcile to the 20,000-point starting scores",
    )

    fan_results = result["winner_fan_results"]
    _require(isinstance(fan_results, dict), "result", "winner_fan_results must be an object")
    _require(
        set(fan_results) == {str(seat) for seat in winners},
        "result",
        "winner_fan_results must contain every winner and no other seat",
    )
    if win_type == "draw":
        _require(
            result["total_fans"] is None
            and result["fan_details"] == []
            and fan_results == {},
            "result",
            "draw result cannot include fan data",
        )
    else:
        for seat_text, fan in fan_results.items():
            _require(
                isinstance(fan, dict)
                and fan.keys() == {"seat", "total_fans", "fan_details"},
                "result",
                "winner fan result has an invalid shape",
            )
            total = fan["total_fans"]
            details = fan["fan_details"]
            _require(
                _integer(total, minimum=0)
                and isinstance(details, list)
                and all(
                    isinstance(item, dict)
                    and item.keys() == {"name", "fans"}
                    and isinstance(item["name"], str)
                    and _integer(item["fans"], minimum=0)
                    for item in details
                )
                and sum(item["fans"] for item in details) == total,
                "result",
                f"fan details for seat {seat_text} do not sum to total_fans",
            )
        if len(winners) == 1:
            winner_fan = fan_results[str(winners[0])]
            _require(
                result["total_fans"] == winner_fan["total_fans"]
                and result["fan_details"] == winner_fan["fan_details"],
                "result",
                "single-winner fan summary is inconsistent",
            )
        else:
            _require(
                result["total_fans"] is None and result["fan_details"] == [],
                "result",
                "multi-winner result must keep fan data per winner",
            )


def _validate_dataset_file(
    path: str | Path,
    *,
    max_errors: int = 100,
    measured_decisions_per_hour: float | None = None,
    target_decisions: int = 1_000_000,
) -> ValidationReport:
    if type(max_errors) is not int or max_errors < 1:
        raise ValueError("max_errors must be a positive integer")
    if type(target_decisions) is not int or target_decisions < 1:
        raise ValueError("target_decisions must be a positive integer")
    if measured_decisions_per_hour is not None and (
        not isinstance(measured_decisions_per_hour, (int, float))
        or isinstance(measured_decisions_per_hour, bool)
        or not math.isfinite(measured_decisions_per_hour)
        or measured_decisions_per_hour <= 0
    ):
        raise ValueError("measured_decisions_per_hour must be a positive finite number")

    issues: list[ValidationIssue] = []
    error_count = 0
    records_seen = 0
    games_seen = 0
    seen_game_ids: set[str] = set()

    current_game_id: str | None = None
    current_count = 0
    current_seed: int | None = None
    current_decision_keys: list[tuple[str, str]] = []
    current_game_valid = True
    current_metadata: dict[str, Any] | None = None
    terminal: dict[str, Any] | None = None
    terminal_line: int | None = None
    current_last_line: int | None = None
    wind_observations: list[tuple[int, int, int, int]] = []
    current_winning_seats: list[int] = []
    complete_game_data: dict[str, dict[str, Any]] = {}
    observed_seeds: set[int] = set()
    observed_game_seeds: set[tuple[str, int]] = set()

    def add_issue(
        line: int | None,
        game_id: str | None,
        category: str,
        message: str,
    ) -> None:
        nonlocal error_count, current_game_valid
        error_count += 1
        if current_game_id is not None:
            current_game_valid = False
        if len(issues) < max_errors:
            issues.append(ValidationIssue(
                line=line,
                game_id=game_id,
                category=category,
                message=message,
                recommendation=SUGGESTIONS[category],
            ))

    def finish_game() -> None:
        if current_game_id is None:
            return
        if terminal is None or terminal_line != current_last_line:
            add_issue(
                current_last_line,
                current_game_id,
                "sequence",
                "game is missing its terminal summary on the final decision record",
            )
            return
        if terminal.get("completed") is not True:
            add_issue(terminal_line, current_game_id, "result", "terminal.completed must be true")
        if terminal.get("decision_count") != current_count:
            add_issue(
                terminal_line,
                current_game_id,
                "sequence",
                f"terminal decision_count is {terminal.get('decision_count')}, found {current_count}",
            )
        try:
            _validate_result(terminal.get("result"))
            assert current_metadata is not None
            result = terminal["result"]
            for seat, seat_wind, round_wind, line in wind_observations:
                _require(
                    seat_wind == (seat - result["dealer_seat"]) % 4,
                    "observation",
                    "seat_wind is inconsistent with dealer_seat",
                )
                _require(
                    round_wind == result["round_wind"],
                    "observation",
                    "round_wind is inconsistent with terminal result",
                )
            winning_actions = set(current_winning_seats)
            winners = set(result["winner_seats"])
            _require(
                winning_actions == winners,
                "result",
                "WIN decisions do not match the terminal winner_seats",
            )
        except (RecordError, KeyError, TypeError) as error:
            category = error.category if isinstance(error, RecordError) else "result"
            add_issue(terminal_line, current_game_id, category, str(error))
        if current_game_valid and current_seed is not None:
            complete_game_data[current_game_id] = {
                "seed": current_seed,
                "decision_keys": tuple(current_decision_keys),
                "decision_count": current_count,
                "teacher_version": (
                    current_metadata["strategy_version"]
                    if current_metadata is not None
                    else ""
                ),
            }

    try:
        stream = Path(path).open("rb")
    except OSError:
        raise

    with stream:
        for line_number, raw_line in enumerate(stream, start=1):
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                add_issue(
                    line_number,
                    current_game_id,
                    "format",
                    f"invalid UTF-8 JSONL record: {error}",
                )
                continue
            records_seen += 1
            if (
                isinstance(record, dict)
                and _integer(record.get("base_seed"), minimum=0)
            ):
                observed_seeds.add(record["base_seed"])
            game_id = record.get("game_id") if isinstance(record, dict) else None
            if not isinstance(game_id, str) or not game_id:
                add_issue(line_number, None, "format", "game_id is missing or invalid")
                continue
            if (
                isinstance(record, dict)
                and _integer(record.get("base_seed"), minimum=0)
            ):
                observed_game_seeds.add((game_id, record["base_seed"]))

            if game_id != current_game_id:
                finish_game()
                repeated_game = game_id in seen_game_ids
                if repeated_game:
                    complete_game_data.pop(game_id, None)
                seen_game_ids.add(game_id)
                games_seen += 1
                current_game_id = game_id
                current_count = 0
                current_seed = None
                current_decision_keys = []
                current_game_valid = not repeated_game
                current_metadata = None
                terminal = None
                terminal_line = None
                current_last_line = None
                wind_observations = []
                current_winning_seats = []
                if repeated_game:
                    add_issue(
                        line_number,
                        game_id,
                        "sequence",
                        "game records are split into multiple non-contiguous blocks",
                    )

            current_last_line = line_number
            try:
                parsed_game_id, seat, metadata, parsed_record = _validate_record(record)
                _require(
                    parsed_game_id == current_game_id,
                    "sequence",
                    "record game_id changed inside a game block",
                )
                if parsed_record["decision_id"] != str(current_count):
                    add_issue(
                        line_number,
                        game_id,
                        "sequence",
                        f"expected decision_id {current_count}, found {parsed_record['decision_id']}",
                    )
                seed = parsed_record["base_seed"]
                if current_seed is None:
                    current_seed = seed
                elif current_seed != seed:
                    add_issue(
                        line_number,
                        game_id,
                        "sequence",
                        "base_seed changed within the game",
                    )
                current_decision_keys.append((
                    parsed_game_id,
                    parsed_record["decision_id"],
                ))
                current_count += 1

                stable_metadata = {
                    "seat_names": metadata.get("seat_names"),
                    "bot_styles": metadata.get("bot_styles"),
                    "strategy_version": parsed_record["strategy_version"],
                }
                if current_metadata is None:
                    current_metadata = stable_metadata
                elif stable_metadata != current_metadata:
                    add_issue(
                        line_number,
                        game_id,
                        "sequence",
                        "game seat/style metadata changed within the game",
                    )

                if "terminal" in metadata:
                    if terminal is not None:
                        add_issue(
                            line_number,
                            game_id,
                            "sequence",
                            "terminal summary appears more than once in a game",
                        )
                    terminal = metadata["terminal"]
                    terminal_line = line_number
                if parsed_record["action"]["action"] == ActionType.WIN.value:
                    current_winning_seats.append(seat)
                observation = parsed_record["observation"]
                wind_observations.append((
                    seat,
                    observation["seat_wind"],
                    observation["round_wind"],
                    line_number,
                ))
            except (RecordError, TypeError, KeyError, ValueError) as error:
                category = error.category if isinstance(error, RecordError) else "format"
                add_issue(line_number, game_id, category, str(error))

    finish_game()
    if records_seen == 0:
        add_issue(None, None, "format", "dataset is empty")
    complete_game_ids = tuple(complete_game_data)
    complete_game_seeds = tuple(
        int(complete_game_data[game_id]["seed"])
        for game_id in complete_game_ids
    )
    complete_game_decision_counts = tuple(
        int(complete_game_data[game_id]["decision_count"])
        for game_id in complete_game_ids
    )
    complete_game_teacher_versions = tuple(
        str(complete_game_data[game_id]["teacher_version"])
        for game_id in complete_game_ids
    )
    decision_keys = {
        key
        for game in complete_game_data.values()
        for key in game["decision_keys"]
    }
    duplicate_decisions = sum(
        len(game["decision_keys"]) - len(set(game["decision_keys"]))
        for game in complete_game_data.values()
    )
    return ValidationReport(
        records=records_seen,
        games=games_seen,
        error_count=error_count,
        issues=tuple(issues),
        complete_games=len(complete_game_ids),
        effective_decisions=len(decision_keys),
        duplicate_decisions=duplicate_decisions,
        complete_game_ids=complete_game_ids,
        complete_game_seeds=complete_game_seeds,
        complete_game_decision_counts=complete_game_decision_counts,
        complete_game_teacher_versions=complete_game_teacher_versions,
        observed_seeds=tuple(sorted(observed_seeds)),
        observed_game_ids=tuple(seen_game_ids),
        observed_game_seeds=tuple(sorted(observed_game_seeds)),
        measured_decisions_per_hour=(
            float(measured_decisions_per_hour)
            if measured_decisions_per_hour is not None
            else None
        ),
        target_decisions=target_decisions,
    )


def validate_dataset(
    paths: str | Path | Sequence[str | Path],
    *,
    max_errors: int = 100,
    measured_decisions_per_hour: float | None = None,
    target_decisions: int = 1_000_000,
    reserved_seeds: Iterable[int] = (),
    teacher_version: str = DEFAULT_TEACHER_VERSION,
) -> ValidationReport:
    if not isinstance(teacher_version, str) or not teacher_version.strip():
        raise ValueError("teacher_version must be a non-empty string")
    reserved = tuple(reserved_seeds)
    if any(not _integer(seed, minimum=0) for seed in reserved):
        raise ValueError("reserved_seeds must contain non-negative integers")
    reserved_set = set(reserved)
    if isinstance(paths, (str, Path)):
        dataset_paths = (Path(paths),)
    else:
        dataset_paths = tuple(Path(path) for path in paths)
    if not dataset_paths:
        raise ValueError("at least one dataset path is required")

    reports = [
        _validate_dataset_file(
            path,
            max_errors=max_errors,
            measured_decisions_per_hour=measured_decisions_per_hour,
            target_decisions=target_decisions,
        )
        for path in dataset_paths
    ]
    candidates: list[tuple[str, int, int, str, tuple[tuple[str, str], ...]]] = []
    for report in reports:
        candidates.extend(
            (
                game_id,
                seed,
                decision_count,
                version,
                tuple(
                    (game_id, str(index))
                    for index in range(decision_count)
                ),
            )
            for game_id, seed, decision_count, version in zip(
                report.complete_game_ids,
                report.complete_game_seeds,
                report.complete_game_decision_counts,
                report.complete_game_teacher_versions,
            )
        )

    game_id_counts = Counter(
        game_id for report in reports for game_id in report.observed_game_ids
    )
    seed_counts = Counter(
        seed for report in reports for _, seed in report.observed_game_seeds
    )
    candidate_key_counts = Counter(
        key for candidate in candidates for key in candidate[4]
    )
    duplicate_keys = {
        key for key, count in candidate_key_counts.items() if count > 1
    }
    duplicate_decisions = sum(
        count - 1
        for count in candidate_key_counts.values()
        if count > 1
    )
    issues = [issue for report in reports for issue in report.issues]
    error_count = sum(report.error_count for report in reports)
    selected: list[tuple[str, int, int, str, tuple[tuple[str, str], ...]]] = []
    issue_limit = max_errors
    reported_reserved_seeds: set[int] = set()

    def exclude(candidate, message: str, category: str = "sequence") -> None:
        nonlocal error_count
        error_count += 1
        if len(issues) < issue_limit:
            issues.append(ValidationIssue(
                line=None,
                game_id=candidate[0],
                category=category,
                message=message,
                recommendation=SUGGESTIONS[category],
            ))

    for candidate in candidates:
        game_id, seed, _, version, _ = candidate
        if game_id_counts[game_id] != 1:
            exclude(candidate, "game_id is duplicated across dataset files")
        elif seed_counts[seed] != 1:
            exclude(candidate, f"base_seed {seed} is duplicated across complete games")
        elif seed in reserved_set:
            reported_reserved_seeds.add(seed)
            exclude(
                candidate,
                f"base_seed {seed} overlaps a reserved validation seed",
            )
        elif any(key in duplicate_keys for key in candidate[4]):
            exclude(candidate, "decision key is duplicated across dataset files")
        elif version != teacher_version:
            exclude(
                candidate,
                f"strategy_version {version!r} does not match required "
                f"teacher_version {teacher_version!r}",
                "format",
            )
        else:
            selected.append(candidate)

    observed_reserved_seeds = reserved_set & {
        seed for report in reports for seed in report.observed_seeds
    }
    for seed in sorted(observed_reserved_seeds - reported_reserved_seeds):
        exclude(
            (f"seed:{seed}", seed, 0, "", ()),
            f"observed base_seed {seed} overlaps a reserved validation seed",
        )

    selected_keys = [key for candidate in selected for key in candidate[4]]
    all_issues = tuple(issues[:max_errors])
    return ValidationReport(
        records=sum(report.records for report in reports),
        games=sum(report.games for report in reports),
        error_count=error_count,
        issues=all_issues,
        complete_games=len(selected),
        effective_decisions=len(set(selected_keys)),
        duplicate_decisions=duplicate_decisions,
        complete_game_ids=tuple(candidate[0] for candidate in selected),
        complete_game_seeds=tuple(candidate[1] for candidate in selected),
        complete_game_decision_counts=tuple(candidate[2] for candidate in selected),
        complete_game_teacher_versions=tuple(candidate[3] for candidate in selected),
        observed_seeds=tuple(sorted({
            seed for report in reports for seed in report.observed_seeds
        })),
        observed_game_ids=tuple(
            game_id for report in reports for game_id in report.observed_game_ids
        ),
        observed_game_seeds=tuple(
            pair for report in reports for pair in report.observed_game_seeds
        ),
        reserved_seed_overlaps=tuple(sorted(
            observed_reserved_seeds
        )),
        measured_decisions_per_hour=measured_decisions_per_hour,
        target_decisions=target_decisions,
    )


class _ReplayMismatch(ValueError):
    def __init__(
        self,
        step: int,
        category: str,
        message: str,
        *,
        expected: object = None,
        actual: object = None,
    ) -> None:
        super().__init__(message)
        self.step = step
        self.category = category
        self.expected = expected
        self.actual = actual


def _action_payload(action: object) -> dict[str, object]:
    return {
        "id": action.id,
        "action": action.action.value,
        "tile": action.tile,
        "tiles": list(action.tiles),
        "kong_type": action.kong_type,
    }


def _replay_teacher_game(
    rows: Sequence[dict[str, Any]],
) -> None:
    from src.rules.rule import RulesetConfig
    from src.strategy.evaluation_game import play_round
    from src.strategy.evaluation_plan import EvaluationGame, make_game_state
    from src.rules.weighted_policy import WeightedPolicyWrapper

    if not rows:
        raise _ReplayMismatch(0, "source", "抽樣牌局沒有決策紀錄")
    first = rows[0]
    seed = first["base_seed"]
    game_id = first["game_id"]
    styles = first["game_metadata"]["bot_styles"]
    if (
        not isinstance(styles, list)
        or len(styles) != 4
        or any(style not in BOT_STYLE_PRESETS for style in styles)
    ):
        raise _ReplayMismatch(0, "source", "牌局缺少有效的四家教師風格")

    config = RulesetConfig()
    state = make_game_state(EvaluationGame(seed, 0), config)
    if state.game_id != game_id:
        raise _ReplayMismatch(
            0,
            "source",
            "game_id 與規則引擎依 seed 建立的牌局不一致",
            expected=game_id,
            actual=state.game_id,
        )

    position = [0]

    class ComparingTeacher:
        def __init__(self, style: str) -> None:
            self.policy = WeightedPolicyWrapper(style)

        def decide(self, observation, legal_actions):
            step = position[0]
            if step >= len(rows):
                raise _ReplayMismatch(
                    step,
                    "action",
                    "重播產生了原始分檔沒有的決策步",
                )
            decision = self.policy.decide(observation, tuple(legal_actions))
            actual = _action_payload(decision.action)
            expected = rows[step]["action"]
            if actual != expected:
                raise _ReplayMismatch(
                    step,
                    "action",
                    "重播實選動作與分檔不一致",
                    expected=expected,
                    actual=actual,
                )
            position[0] += 1
            return decision

    policies = tuple(ComparingTeacher(style) for style in styles)
    try:
        result = play_round(state, policies, config)
        state.assert_card_conservation(
            config.rule_mechanics.auto_flower_replacement,
            phase="after replayed round",
        )
    except _ReplayMismatch:
        raise
    except (AssertionError, RuntimeError, ValueError) as error:
        raise _ReplayMismatch(
            position[0],
            "replay",
            f"教師重播無法繼續：{error}",
        ) from error

    if position[0] != len(rows):
        raise _ReplayMismatch(
            position[0],
            "action",
            "重播結束時仍有未消耗的分檔決策紀錄",
            expected=len(rows),
            actual=position[0],
        )
    terminal = rows[-1]["game_metadata"]["terminal"]
    expected_scores = terminal["result"]["scores_dict"]
    actual_scores = {
        str(seat): result.scores_dict[seat]
        for seat in range(4)
    }
    if actual_scores != expected_scores:
        raise _ReplayMismatch(
            len(rows) - 1,
            "scores",
            "終局四家分數與原始分檔不一致",
            expected=expected_scores,
            actual=actual_scores,
        )


def verify_sampled_replays(
    paths: str | Path | Sequence[str | Path],
    *,
    sample_games: int = 20,
    random_seed: int = 0,
    teacher_version: str = DEFAULT_TEACHER_VERSION,
    reserved_seeds: Iterable[int] = (),
) -> ReplayVerificationReport:
    if type(sample_games) is not int or sample_games < 1:
        raise ValueError("sample_games must be a positive integer")
    if type(random_seed) is not int or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    requested_paths = (
        (Path(paths),)
        if isinstance(paths, (str, Path))
        else tuple(Path(path) for path in paths)
    )
    dataset_paths = _expand_dataset_paths(requested_paths)
    report = validate_dataset(
        dataset_paths,
        target_decisions=1,
        teacher_version=teacher_version,
        reserved_seeds=reserved_seeds,
    )
    eligible = list(zip(
        report.complete_game_ids,
        report.complete_game_seeds,
        report.complete_game_decision_counts,
    ))
    selected = random.Random(random_seed).sample(
        eligible,
        min(sample_games, len(eligible)),
    )
    if not selected:
        return ReplayVerificationReport(0, 0, ())
    selected_seeds = {game_id: seed for game_id, seed, _ in selected}
    rows_by_game: dict[str, list[dict[str, Any]]] = {
        game_id: [] for game_id, _, _ in selected
    }
    locations: dict[str, Path] = {}
    for path in dataset_paths:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"invalid JSON during replay sampling: {path}:{line_number}: {error}"
                    ) from error
                game_id = record.get("game_id") if isinstance(record, dict) else None
                if game_id not in selected_seeds:
                    continue
                if record.get("base_seed") != selected_seeds[game_id]:
                    continue
                rows_by_game[game_id].append(record)
                locations[game_id] = path

    issues: list[ReplayVerificationIssue] = []
    quarantined: set[Path] = set()
    verified_games = 0
    for game_id, seed, expected_count in selected:
        shard = locations.get(game_id)
        if shard is None:
            raise ValueError(
                f"sampled game {game_id} disappeared while reading replay source files"
            )
        if shard in quarantined:
            continue
        if len(rows_by_game[game_id]) != expected_count:
            mismatch = _ReplayMismatch(
                min(len(rows_by_game[game_id]), expected_count),
                "source",
                "抽樣後讀取的決策筆數與初始清點結果不同",
                expected=expected_count,
                actual=len(rows_by_game[game_id]),
            )
            quarantined.add(shard)
            issues.append(ReplayVerificationIssue(
                shard=shard,
                game_id=game_id,
                seed=seed,
                step=mismatch.step,
                category=mismatch.category,
                message=str(mismatch),
                expected=mismatch.expected,
                actual=mismatch.actual,
            ))
            continue
        try:
            _replay_teacher_game(rows_by_game[game_id])
        except _ReplayMismatch as error:
            quarantined.add(shard)
            issues.append(ReplayVerificationIssue(
                shard=shard,
                game_id=game_id,
                seed=seed,
                step=error.step,
                category=error.category,
                message=str(error),
                expected=error.expected,
                actual=error.actual,
            ))
        else:
            verified_games += 1
    return ReplayVerificationReport(
        sampled_games=len(selected),
        verified_games=verified_games,
        issues=tuple(issues),
    )


def export_standard_sample_package(
    dataset_path: str | Path | Sequence[str | Path],
    output_path: str | Path,
    report: ValidationReport,
    *,
    sample_games: int = 3,
) -> Path:
    if type(sample_games) is not int or sample_games < 1:
        raise ValueError("sample_games must be a positive integer")
    if report.measured_decisions_per_hour is None:
        raise ValueError(
            "sample package export requires measured_decisions_per_hour"
        )

    selected_game_ids = report.complete_game_ids[:sample_games]
    if not selected_game_ids:
        raise ValueError("no complete valid games are available for the sample package")

    dataset_paths = (
        (Path(dataset_path),)
        if isinstance(dataset_path, (str, Path))
        else tuple(Path(path) for path in dataset_path)
    )
    output_path = Path(output_path)
    if any(path.resolve() == output_path.resolve() for path in dataset_paths):
        raise ValueError("sample package output must not overwrite a source dataset")
    selected = set(selected_game_ids)
    raw_samples: list[bytes] = []
    sample_records: list[dict[str, Any]] = []
    for source_path in dataset_paths:
        with source_path.open("rb") as stream:
            for raw_line in stream:
                try:
                    record = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(record, dict) and record.get("game_id") in selected:
                    raw_samples.append(
                        raw_line if raw_line.endswith(b"\n") else raw_line + b"\n"
                    )
                    sample_records.append(record)

    found_game_ids = {record["game_id"] for record in sample_records}
    if found_game_ids != selected:
        raise ValueError(
            "could not extract every selected complete game from the source dataset"
        )

    sample_seeds = sorted({record["base_seed"] for record in sample_records})
    sample_decision_keys = {
        (record["game_id"], record["decision_id"])
        for record in sample_records
    }
    manifest = {
        "package_format": "mahjong-vlog-bc-standard-sample-v1",
        "source_dataset": (
            dataset_paths[0].name
            if len(dataset_paths) == 1
            else [path.name for path in dataset_paths]
        ),
        "sample_file": "samples.jsonl",
        "sample_games": len(found_game_ids),
        "sample_records": len(sample_records),
        "sample_unique_decisions": len(sample_decision_keys),
        "unique_decision_key": ["game_id", "decision_id"],
        "teacher": {
            "strategy_versions": sorted({
                record["strategy_version"] for record in sample_records
            }),
            "data_generation_versions": sorted({
                record["data_gen_version"] for record in sample_records
            }),
            "ruleset_versions": sorted({
                record["ruleset_version"] for record in sample_records
            }),
            "bot_styles": sorted({
                record["bot_style"] for record in sample_records
            }),
        },
        "seed_segment": {
            "start": sample_seeds[0],
            "end": sample_seeds[-1],
            "seeds": sample_seeds,
        },
        "production": {
            "measured_effective_decisions_per_hour": (
                report.measured_decisions_per_hour
            ),
            "target_decisions": report.target_decisions,
            "validated_effective_decisions": report.effective_decisions,
            "remaining_decisions": report.remaining_decisions,
            "estimated_remaining_hours": report.estimated_remaining_hours,
            "benchmark_source": (
                "generate_batch_data.py --benchmark; explicitly supplied by user"
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as archive_stream:
        with ZipFile(archive_stream, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("samples.jsonl", b"".join(raw_samples))
            archive.writestr(
                "manifest.json",
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=2,
                ).encode("utf-8"),
            )
    return output_path


def _format_hours(hours: float) -> str:
    days = int(hours // 24)
    remaining_hours = hours - days * 24
    return (
        f"{hours:,.2f} 小時"
        f"（{days:,} 天 {remaining_hours:.2f} 小時）"
    )


def _parse_measured_rate(value: str) -> float:
    try:
        rate = float(value.replace(",", "").strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "measured decisions per hour must be a positive number"
        ) from error
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError(
            "measured decisions per hour must be a positive finite number"
        )
    return rate


def _parse_seed_list(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "reserved seeds must be comma-separated non-negative integers"
        ) from error
    if any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("reserved seeds must be non-negative")
    return seeds


def _load_reserved_seeds(path: Path) -> tuple[int, ...]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return _parse_seed_list(text.replace("\n", ",").replace(" ", ","))
    if not isinstance(data, list) or any(
        not _integer(seed, minimum=0) for seed in data
    ):
        raise ValueError("reserved seed file must contain a JSON array of non-negative integers")
    return tuple(data)


def _expand_dataset_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.rglob("*.jsonl")))
        else:
            expanded.append(path)
    unique_paths = tuple(dict.fromkeys(path.resolve() for path in expanded))
    if not unique_paths:
        raise ValueError("no JSONL dataset files were found")
    return unique_paths


def _resolve_generation_rate(
    measured_decisions_per_hour: float | None,
    latest_batch_manifest: Path | None,
) -> tuple[float | None, str | None]:
    if measured_decisions_per_hour is not None:
        if (
            isinstance(measured_decisions_per_hour, bool)
            or not isinstance(measured_decisions_per_hour, (int, float))
            or not math.isfinite(measured_decisions_per_hour)
            or measured_decisions_per_hour <= 0
        ):
            raise ValueError("measured_decisions_per_hour must be a positive finite number")
        return float(measured_decisions_per_hour), "command_line_override"
    if latest_batch_manifest is None:
        return None, None

    try:
        manifest = json.loads(latest_batch_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"cannot read latest batch manifest {latest_batch_manifest}: {error}"
        ) from error
    production = manifest.get("production") if isinstance(manifest, dict) else None
    rate = (
        production.get("measured_effective_decisions_per_hour")
        if isinstance(production, dict)
        else None
    )
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError(
            "latest batch manifest has no valid "
            "production.measured_effective_decisions_per_hour"
        )
    return float(rate), str(latest_batch_manifest.resolve())


def build_handoff_report(
    paths: str | Path | Sequence[str | Path],
    *,
    target_decisions: int = 10_000_000,
    teacher_version: str = DEFAULT_TEACHER_VERSION,
    reserved_seeds: Iterable[int] = (),
    measured_decisions_per_hour: float | None = None,
    speed_source: str | None = None,
    replay_report: ReplayVerificationReport | None = None,
) -> dict[str, Any]:
    if type(target_decisions) is not int or target_decisions < 1:
        raise ValueError("target_decisions must be a positive integer")
    requested_paths = (
        (Path(paths),)
        if isinstance(paths, (str, Path))
        else tuple(Path(path) for path in paths)
    )
    dataset_paths = _expand_dataset_paths(requested_paths)
    reserved = set(reserved_seeds)
    file_reports: dict[Path, ValidationReport] = {}
    quarantined: dict[Path, set[str]] = {}
    readable_candidates: list[Path] = []

    def isolate(path: Path, reason: str) -> None:
        quarantined.setdefault(path, set()).add(reason)

    for path in dataset_paths:
        try:
            file_report = _validate_dataset_file(
                path,
                target_decisions=target_decisions,
            )
        except OSError as error:
            isolate(path, f"無法讀取：{error}")
            continue
        file_reports[path] = file_report
        if file_report.error_count:
            first_issue = (
                f"{file_report.issues[0].category}: {file_report.issues[0].message}"
                if file_report.issues
                else f"{file_report.error_count} 個驗證錯誤"
            )
            isolate(path, first_issue)
        versions = set(file_report.complete_game_teacher_versions)
        if versions and versions != {teacher_version}:
            isolate(path, f"教師版本不符：{sorted(versions)}")
        overlaps = reserved.intersection(file_report.observed_seeds)
        if overlaps:
            isolate(path, f"與預留驗證集 seed 重疊：{sorted(overlaps)}")
        if path not in quarantined:
            readable_candidates.append(path)

    game_id_files: dict[str, set[Path]] = {}
    seed_files: dict[int, set[Path]] = {}
    for path in readable_candidates:
        file_report = file_reports[path]
        for game_id in file_report.observed_game_ids:
            game_id_files.setdefault(game_id, set()).add(path)
        file_seed_counts = Counter(
            seed for _, seed in file_report.observed_game_seeds
        )
        for seed, count in file_seed_counts.items():
            seed_files.setdefault(seed, set()).add(path)
            if count > 1:
                isolate(path, f"檔內 seed {seed} 重複")

    for game_id, owners in game_id_files.items():
        if len(owners) > 1:
            for path in owners:
                isolate(path, f"跨檔局號重複：{game_id}")
    for seed, owners in seed_files.items():
        if len(owners) > 1:
            for path in owners:
                isolate(path, f"跨檔 seed 重複：{seed}")
    if replay_report is not None:
        for path in replay_report.quarantined_files:
            resolved_path = path.resolve()
            if resolved_path in dataset_paths:
                for issue in replay_report.issues:
                    if issue.shard.resolve() == resolved_path:
                        isolate(
                            resolved_path,
                            f"重播失敗，局 {issue.game_id}、步號 {issue.step}："
                            f"{issue.message}",
                        )

    normal_paths = tuple(
        path for path in readable_candidates if path not in quarantined
    )
    if normal_paths:
        aggregate = validate_dataset(
            normal_paths,
            target_decisions=target_decisions,
            reserved_seeds=reserved,
            teacher_version=teacher_version,
        )
        if aggregate.error_count:
            raise RuntimeError(
                "正常檔再次跨檔清點時仍有錯誤："
                + "; ".join(issue.message for issue in aggregate.issues[:3])
            )
    else:
        aggregate = ValidationReport(
            records=0,
            games=0,
            error_count=0,
            issues=(),
            target_decisions=target_decisions,
        )

    if measured_decisions_per_hour is not None and (
        isinstance(measured_decisions_per_hour, bool)
        or not isinstance(measured_decisions_per_hour, (int, float))
        or not math.isfinite(measured_decisions_per_hour)
        or measured_decisions_per_hour <= 0
    ):
        raise ValueError("measured_decisions_per_hour must be a positive finite number")
    rate = (
        float(measured_decisions_per_hour)
        if measured_decisions_per_hour is not None
        else None
    )
    readable_files = [
        {
            "path": str(path),
            "games": file_reports[path].complete_games,
            "effective_decisions": file_reports[path].effective_decisions,
        }
        for path in normal_paths
    ]
    isolated_files = [
        {"path": str(path), "reasons": sorted(reasons)}
        for path, reasons in sorted(
            quarantined.items(),
            key=lambda item: str(item[0]),
        )
    ]
    return {
        "report_type": "mahjong-vlog-bc-dataset-handoff-v1",
        "teacher_version": teacher_version,
        "target_decisions": target_decisions,
        "readable_normal_files": readable_files,
        "isolated_bad_files": isolated_files,
        "readable_file_count": len(readable_files),
        "isolated_file_count": len(isolated_files),
        "complete_games": aggregate.complete_games,
        "unique_seed_count": aggregate.complete_games,
        "effective_decisions": aggregate.effective_decisions,
        "remaining_decisions": aggregate.remaining_decisions,
        "measured_effective_decisions_per_hour": rate,
        "speed_source": speed_source,
        "estimated_remaining_hours": aggregate.remaining_decisions / rate
        if rate is not None
        else None,
        "estimated_remaining_time": (
            _format_hours(aggregate.remaining_decisions / rate)
            if rate is not None
            else None
        ),
    }


def write_handoff_report(
    path: str | Path,
    report: Mapping[str, object],
    *,
    protected_paths: Iterable[str | Path] = (),
) -> Path:
    output_path = Path(path).resolve()
    protected = {Path(item).resolve() for item in protected_paths}
    if output_path in protected:
        raise ValueError("handoff report must not overwrite an input dataset or manifest")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output_path


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _load_reserved_split_seeds(path: Path) -> dict[str, tuple[int, ...]]:
    data = _read_json_object(path, "reserved seed config")
    splits = {}
    for name in ("val", "test"):
        seeds = data.get(f"{name}_seeds")
        if not isinstance(seeds, list) or not seeds or any(
            not _integer(seed, minimum=0) for seed in seeds
        ):
            raise ValueError(
                f"reserved seed config must contain a non-empty {name}_seeds list"
            )
        splits[name] = tuple(seeds)
    all_seeds = (*splits["val"], *splits["test"])
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("reserved validation and test seeds must not overlap")
    return splits


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid {label} path: {value!r}")
    relative = PureWindowsPath(value)
    if relative.is_absolute() or relative.drive or any(
        part in (".", "..") for part in relative.parts
    ):
        raise ValueError(f"invalid {label} path: {value!r}")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{label} path escapes dataset directory: {value}")
    return path


def build_w13_shard_lists(
    manifest_path: str | Path,
    completion_path: str | Path,
    reserved_seed_config: str | Path,
    *,
    teacher_version: str = DEFAULT_TEACHER_VERSION,
    extra_reserved_seeds: Iterable[int] = (),
    handoff_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = Path(manifest_path).resolve()
    completion_path = Path(completion_path).resolve()
    reserved_seed_config = Path(reserved_seed_config).resolve()
    manifest = _read_json_object(manifest_path, "generation manifest")
    completion = _read_json_object(completion_path, "completion marker")
    reserved_splits = _load_reserved_split_seeds(reserved_seed_config)
    extra_reserved = tuple(extra_reserved_seeds)
    if any(not _integer(seed, minimum=0) for seed in extra_reserved):
        raise ValueError("extra reserved seeds must be non-negative integers")
    reserved = set((*reserved_splits["val"], *reserved_splits["test"], *extra_reserved))

    if completion.get("delivery_ready") is not True:
        raise ValueError("completion marker does not mark the dataset delivery-ready")
    if completion.get("validation_errors") != 0:
        raise ValueError("completion marker reports validation errors")
    if completion.get("reserved_seed_overlaps") != []:
        raise ValueError("completion marker reports reserved-seed overlaps")
    manifest_teacher = manifest.get("teacher")
    completion_teacher = completion.get("teacher")
    if not isinstance(manifest_teacher, dict) or manifest_teacher.get("version") != teacher_version:
        raise ValueError("generation manifest teacher version does not match")
    if not isinstance(completion_teacher, dict) or completion_teacher.get("version") != teacher_version:
        raise ValueError("completion marker teacher version does not match")

    manifest_rows = manifest.get("shards")
    completed_rows = completion.get("shards")
    if not isinstance(manifest_rows, list) or not manifest_rows:
        raise ValueError("generation manifest has no shard list")
    if not isinstance(completed_rows, list):
        raise ValueError("completion marker has no shard list")
    if completion.get("sha256_verified_shards") != len(completed_rows):
        raise ValueError("completion marker verified-shard count does not match")

    rows_by_name: dict[str, dict[str, Any]] = {}
    paths_by_name: dict[str, Path] = {}
    metadata_paths: dict[str, Path] = {}
    resolved_paths: set[Path] = set()
    for row in manifest_rows:
        if not isinstance(row, dict):
            raise ValueError("generation manifest contains an invalid shard entry")
        name = row.get("file")
        path = _manifest_path(manifest_path.parent, name, "shard")
        metadata_path = _manifest_path(
            manifest_path.parent, row.get("metadata_file"), "metadata"
        )
        if not isinstance(name, str):
            raise ValueError("invalid shard filename")
        if name in rows_by_name:
            raise ValueError(f"duplicate shard filename in manifest: {name}")
        if path in resolved_paths:
            raise ValueError(f"duplicate resolved shard path in manifest: {name}")
        if any(not _integer(row.get(key), minimum=1) for key in ("complete_games", "effective_decisions")):
            raise ValueError(f"invalid shard counts in manifest: {name}")
        rows_by_name[name] = row
        paths_by_name[name] = path
        metadata_paths[name] = metadata_path
        resolved_paths.add(path)

    completed_by_name: dict[str, dict[str, Any]] = {}
    for done in completed_rows:
        if not isinstance(done, dict) or not isinstance(done.get("file"), str):
            raise ValueError("completion marker contains an invalid shard entry")
        name = done["file"]
        if name in completed_by_name or name not in rows_by_name:
            raise ValueError(f"completion marker contains duplicate or unknown shard: {name}")
        if any(done.get(key) != rows_by_name[name].get(key)
               for key in ("sha256", "complete_games", "effective_decisions")):
            raise ValueError(f"generation and completion entries disagree for {name}")
        completed_by_name[name] = done
    if (
        sum(row["complete_games"] for row in completed_by_name.values())
        != completion.get("complete_games")
        or sum(row["effective_decisions"] for row in completed_by_name.values())
        != completion.get("effective_decisions")
    ):
        raise ValueError("completion marker totals do not reconcile with its shards")

    manifest_games = manifest.get("complete_games")
    manifest_decisions = manifest.get("effective_decisions")
    if (
        sum(row["complete_games"] for row in rows_by_name.values())
        != manifest_games
        or sum(row["effective_decisions"] for row in rows_by_name.values())
        != manifest_decisions
    ):
        raise ValueError("manifest totals do not reconcile with shard counts")

    if handoff_path is None:
        candidate = manifest_path.parent / "handoff.json"
        handoff_path = candidate if candidate.is_file() else None
    handoff = None
    handoff_isolated: dict[str, list[str]] = {}
    if handoff_path is not None:
        handoff_path = Path(handoff_path).resolve()
        handoff = _read_json_object(handoff_path, "handoff report")
        if handoff.get("teacher_version") != teacher_version:
            raise ValueError("handoff teacher version does not match")
        normal = handoff.get("readable_normal_files")
        isolated = handoff.get("isolated_bad_files")
        if not isinstance(normal, list) or not isinstance(isolated, list):
            raise ValueError("handoff shard lists are missing or invalid")
        if (handoff.get("readable_file_count") != len(normal)
                or handoff.get("isolated_file_count") != len(isolated)):
            raise ValueError("handoff shard counts do not match")
        names_by_path = {path: name for name, path in paths_by_name.items()}
        seen: set[str] = set()
        for item, is_isolated in (
            *((item, False) for item in normal),
            *((item, True) for item in isolated),
        ):
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError("handoff contains an invalid shard entry")
            name = names_by_path.get(Path(item["path"]).resolve())
            if name is None or name in seen:
                raise ValueError(f"handoff contains an unknown or duplicate shard: {item['path']}")
            seen.add(name)
            if is_isolated:
                reasons = item.get("reasons")
                if not isinstance(reasons, list) or not reasons or not all(
                    isinstance(reason, str) and reason for reason in reasons
                ):
                    raise ValueError(f"handoff isolated shard has no reasons: {name}")
                handoff_isolated[name] = reasons
            elif (item.get("games") != rows_by_name[name]["complete_games"]
                  or item.get("effective_decisions") != rows_by_name[name]["effective_decisions"]):
                raise ValueError(f"handoff shard counts disagree with manifest: {name}")
        if seen != set(rows_by_name):
            raise ValueError("handoff does not cover every manifest shard")
        if (
            sum(row["complete_games"] for name, row in rows_by_name.items()
                if name not in handoff_isolated) != handoff.get("complete_games")
            or sum(row["effective_decisions"] for name, row in rows_by_name.items()
                   if name not in handoff_isolated) != handoff.get("effective_decisions")
        ):
            raise ValueError("handoff totals do not reconcile with its readable shards")
    elif set(completed_by_name) != set(rows_by_name):
        raise ValueError("completion marker does not cover all shards and handoff is missing")

    available_shards: list[dict[str, Any]] = []
    quarantined_shards: list[dict[str, Any]] = []
    shard_reports: dict[str, ValidationReport] = {}
    shard_paths: dict[str, Path] = {}

    for name, row in rows_by_name.items():
        reasons = [f"handoff quarantine: {reason}" for reason in handoff_isolated.get(name, [])]
        shard_path = paths_by_name[name]
        shard_paths[name] = shard_path
        try:
            metadata = _read_json_object(metadata_paths[name], "shard metadata")
            if (
                metadata.get("file") != name
                or metadata.get("sha256") != row.get("sha256")
                or metadata.get("complete_games") != row.get("complete_games")
                or metadata.get("effective_decisions") != row.get("effective_decisions")
            ):
                reasons.append("shard metadata disagrees with generation manifest")
        except ValueError as error:
            reasons.append(str(error))

        try:
            if _sha256_file(shard_path) != row.get("sha256"):
                reasons.append("SHA-256 does not match generation manifest")
            report = _validate_dataset_file(shard_path)
            shard_reports[name] = report
            if report.error_count:
                first_issue = report.issues[0].message if report.issues else "validation error"
                reasons.append(f"dataset validation failed: {first_issue}")
            if set(report.complete_game_teacher_versions) != {teacher_version}:
                reasons.append("shard teacher version does not match")
            if (
                report.complete_games != row.get("complete_games")
                or report.effective_decisions != row.get("effective_decisions")
            ):
                reasons.append("validated counts disagree with generation manifest")
            seed_counts = Counter(seed for _, seed in report.observed_game_seeds)
            duplicate_seeds = sorted(
                seed for seed, count in seed_counts.items() if count > 1
            )
            if duplicate_seeds:
                reasons.append(f"duplicate base_seed values within shard: {duplicate_seeds}")
            overlap = reserved.intersection(report.observed_seeds)
            if overlap:
                reasons.append(f"reserved validation/test seeds overlap: {sorted(overlap)}")
        except (OSError, ValueError) as error:
            reasons.append(f"cannot validate shard: {error}")

        if reasons:
            quarantined_shards.append({
                "file": name,
                "path": str(shard_path),
                "sha256": row.get("sha256"),
                "complete_games": row.get("complete_games"),
                "effective_decisions": row.get("effective_decisions"),
                "reasons": sorted(set(reasons)),
            })

    eligible = set(shard_reports) - {row["file"] for row in quarantined_shards}
    game_owners: dict[str, set[str]] = {}
    seed_owners: dict[int, set[str]] = {}
    for name in eligible:
        report = shard_reports[name]
        for game_id in report.observed_game_ids:
            game_owners.setdefault(game_id, set()).add(name)
        for seed in report.observed_seeds:
            seed_owners.setdefault(seed, set()).add(name)

    cross_shard_reasons: dict[str, set[str]] = {}
    for game_id, owners in game_owners.items():
        if len(owners) > 1:
            for name in owners:
                cross_shard_reasons.setdefault(name, set()).add(
                    f"game_id duplicated across shards: {game_id}"
                )
    for seed, owners in seed_owners.items():
        if len(owners) > 1:
            for name in owners:
                cross_shard_reasons.setdefault(name, set()).add(
                    f"base_seed duplicated across shards: {seed}"
                )

    existing_quarantine = {row["file"]: row for row in quarantined_shards}
    for name, reasons in cross_shard_reasons.items():
        if name in existing_quarantine:
            existing_quarantine[name]["reasons"] = sorted(
                set(existing_quarantine[name]["reasons"]) | reasons
            )
        else:
            row = rows_by_name[name]
            report = shard_reports[name]
            isolated = {
                "file": name,
                "path": str(shard_paths[name]),
                "sha256": row["sha256"],
                "complete_games": report.complete_games,
                "effective_decisions": report.effective_decisions,
                "reasons": sorted(reasons),
            }
            quarantined_shards.append(isolated)
            existing_quarantine[name] = isolated

    quarantined_names = set(existing_quarantine)
    for name in rows_by_name:
        if name in quarantined_names:
            continue
        row = rows_by_name[name]
        report = shard_reports[name]
        available_shards.append({
            "file": name,
            "path": str(shard_paths[name]),
            "sha256": row["sha256"],
            "complete_games": report.complete_games,
            "effective_decisions": report.effective_decisions,
            "seeds": sorted(report.complete_game_seeds),
        })

    recalculated_decisions = sum(
        row["effective_decisions"] for row in available_shards
    )
    recalculated_games = sum(row["complete_games"] for row in available_shards)
    if recalculated_decisions != sum(
        shard_reports[name].effective_decisions
        for name in rows_by_name
        if name not in quarantined_names
    ):
        raise RuntimeError("available-shard decision total failed reconciliation")
    if recalculated_decisions + sum(
        row["effective_decisions"] for row in quarantined_shards
    ) != manifest_decisions:
        raise RuntimeError("available and quarantined totals do not reconcile to source")

    common = {
        "schema_version": 1,
        "source_manifest": str(manifest_path),
        "completion_marker": str(completion_path),
        "reserved_seed_config": str(reserved_seed_config),
        "teacher_version": teacher_version,
        "reserved_seeds": {
            "val": list(reserved_splits["val"]),
            "test": list(reserved_splits["test"]),
            "extra": sorted(set(extra_reserved)),
        },
        "source_shard_count": len(rows_by_name),
        "source_effective_decisions": manifest_decisions,
        "handoff_report": str(handoff_path) if handoff_path is not None else None,
        "handoff_reconciled": (
            recalculated_decisions == handoff["effective_decisions"]
            and recalculated_games == handoff["complete_games"]
            and {row["file"] for row in available_shards}
            == set(rows_by_name) - set(handoff_isolated)
        ) if handoff is not None else None,
    }
    available = {
        **common,
        "split": "train",
        "shard_count": len(available_shards),
        "complete_games": recalculated_games,
        "effective_decisions": recalculated_decisions,
        "shards": available_shards,
    }
    quarantined = {
        **common,
        "split": "quarantine",
        "shard_count": len(quarantined_shards),
        "complete_games": sum(row["complete_games"] for row in quarantined_shards),
        "effective_decisions": sum(
            row["effective_decisions"] for row in quarantined_shards
        ),
        "shards": sorted(quarantined_shards, key=lambda row: row["file"]),
    }
    return available, quarantined


def top_up_dataset(
    dataset_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    target_decisions: int = 1_000_000,
    reserved_seeds: Iterable[int] = (),
    teacher_version: str = DEFAULT_TEACHER_VERSION,
    opponent_weights: dict[str, float] | None = None,
    workers: int = 1,
    measured_decisions_per_hour: float | None = None,
) -> tuple[tuple[Path, ...], ValidationReport]:
    from scripts.generate_batch_data import generate_batch_data
    from src.rules.opponent_pool import OpponentPool

    sources = tuple(Path(path).resolve() for path in dataset_paths)
    reserved = tuple(reserved_seeds)
    report = validate_dataset(
        sources,
        target_decisions=target_decisions,
        reserved_seeds=reserved,
        teacher_version=teacher_version,
        measured_decisions_per_hour=measured_decisions_per_hour,
    )
    output_root = Path(output_dir).resolve()
    if any(source == output_root or output_root in source.parents for source in sources):
        raise ValueError("top-up output directory must not contain source datasets")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError("top-up output directory must be empty")
    output_root.mkdir(parents=True, exist_ok=True)
    if report.remaining_decisions == 0:
        return (), report

    weights = opponent_weights
    pool = OpponentPool(weights)
    generated_files: list[Path] = []
    round_number = 0
    while report.remaining_decisions > 0:
        round_number += 1
        if report.complete_games:
            average_decisions = (
                report.effective_decisions / report.complete_games
            )
        else:
            average_decisions = float(DEFAULT_TOP_UP_GAME_ESTIMATE)
        game_count = min(
            10_000,
            max(1, ceil(report.remaining_decisions / max(average_decisions, 1.0))),
        )
        used_seeds = set(report.observed_seeds) | set(reserved)
        base_seed = max(used_seeds, default=-1) + 1
        round_dir = output_root / f"round_{round_number:03d}"
        batch_files = generate_batch_data(
            game_count,
            min(game_count, 100),
            base_seed,
            round_dir,
            opponent_pool=pool,
            workers=workers,
            teacher_version=teacher_version,
        )
        generated_files.extend(batch_files)
        report = validate_dataset(
            (*sources, *generated_files),
            target_decisions=target_decisions,
            reserved_seeds=reserved,
            teacher_version=teacher_version,
            measured_decisions_per_hour=measured_decisions_per_hour,
        )
        if report.remaining_decisions > 0 and not batch_files:
            raise RuntimeError("top-up generation produced no dataset shards")
    return tuple(generated_files), report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="跨分檔清點 VLOG-BC JSONL，隔離無效對局並可整局補足目標"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s DATA_GEN_VERSION {DATA_GEN_VERSION}",
    )
    parser.add_argument("dataset", type=Path, nargs="*")
    parser.add_argument(
        "--w13-split",
        action="store_true",
        help="比對生成清單、完成標記及保留牌山，輸出可用／隔離分檔清單",
    )
    parser.add_argument(
        "--generation-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_million_shards" / "manifest.json",
    )
    parser.add_argument(
        "--completion-marker",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_million_shards" / "validation_summary.json",
    )
    parser.add_argument(
        "--completion-handoff",
        type=Path,
        help="續產交接報表；未指定時自動使用 manifest 旁的 handoff.json",
    )
    parser.add_argument(
        "--reserved-seed-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "w12_shards.json",
        help="包含 val_seeds/test_seeds 的 JSON 設定",
    )
    parser.add_argument(
        "--available-list",
        type=Path,
        default=PROJECT_ROOT / "reports" / "w13_available_shards.json",
    )
    parser.add_argument(
        "--quarantine-list",
        type=Path,
        default=PROJECT_ROOT / "reports" / "w13_quarantined_shards.json",
    )
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument("--target-decisions", type=int, default=1_000_000)
    parser.add_argument(
        "--teacher-version",
        default=DEFAULT_TEACHER_VERSION,
        help="清點時計入的唯一 strategy_version",
    )
    parser.add_argument(
        "--reserved-seeds",
        type=_parse_seed_list,
        default=(),
        help="預留驗證集 seed，以逗號分隔",
    )
    parser.add_argument(
        "--reserved-seeds-file",
        type=Path,
        help="預留 seed 檔案：JSON 整數陣列或逗號／換行分隔文字",
    )
    parser.add_argument(
        "--top-up",
        action="store_true",
        help="不足目標時以完整對局自動補足",
    )
    parser.add_argument(
        "--top-up-output",
        type=Path,
        help="補足資料輸出目錄；必須為空目錄或不存在",
    )
    parser.add_argument(
        "--opponent-pool-config",
        type=Path,
        help="補足資料的風格配比 JSON（style: weight）",
    )
    parser.add_argument("--top-up-workers", type=int, default=1)
    parser.add_argument(
        "--measured-decisions-per-hour",
        type=_parse_measured_rate,
        help="手動覆寫最近一批分檔的實測有效決策／小時",
    )
    parser.add_argument(
        "--latest-batch-manifest",
        type=Path,
        help="讀取最新生成 Manifest 的實測速度",
    )
    parser.add_argument(
        "--handoff-report",
        type=Path,
        help="輸出供 W13 接續使用的 JSON 總庫存交接報表",
    )
    parser.add_argument(
        "--handoff-target-decisions",
        type=int,
        default=10_000_000,
        help="交接報表目標有效決策筆數（預設 10,000,000）",
    )
    parser.add_argument(
        "--sample-package",
        type=Path,
        help="輸出標準樣本 ZIP（含原始 JSONL 與 manifest）",
    )
    parser.add_argument("--sample-games", type=int, default=3)
    parser.add_argument(
        "--replay-sample-games",
        type=int,
        default=0,
        help="隨機抽樣並由四家教師完整重播的牌局數；0 表示略過",
    )
    parser.add_argument(
        "--replay-seed",
        type=int,
        default=0,
        help="重播抽樣器的固定 seed，便於重現抽樣結果",
    )
    args = parser.parse_args(argv)

    try:
        if args.w13_split:
            if args.available_list.resolve() == args.quarantine_list.resolve():
                raise ValueError("available and quarantine lists must use different paths")
            reserved_seeds = list(args.reserved_seeds)
            if args.reserved_seeds_file is not None:
                reserved_seeds.extend(_load_reserved_seeds(args.reserved_seeds_file))
            available, quarantined = build_w13_shard_lists(
                args.generation_manifest,
                args.completion_marker,
                args.reserved_seed_config,
                teacher_version=args.teacher_version,
                extra_reserved_seeds=reserved_seeds,
                handoff_path=args.completion_handoff,
            )
            manifest = _read_json_object(args.generation_manifest, "generation manifest")
            input_paths = (
                args.generation_manifest,
                args.completion_marker,
                args.reserved_seed_config,
                *((args.reserved_seeds_file,) if args.reserved_seeds_file else ()),
                *((Path(available["handoff_report"]),) if available["handoff_report"] else ()),
                *(Path(row["path"]) for row in available["shards"]),
                *(Path(row["path"]) for row in quarantined["shards"]),
                *(
                    _manifest_path(args.generation_manifest.resolve().parent, row["metadata_file"], "metadata")
                    for row in manifest["shards"]
                ),
            )
            protected = {path.resolve() for path in input_paths}
            if args.available_list.resolve() in protected or args.quarantine_list.resolve() in protected:
                raise ValueError("output lists must not overwrite an input file")
            available_path = write_handoff_report(
                args.available_list, available, protected_paths=input_paths
            )
            quarantine_path = write_handoff_report(
                args.quarantine_list, quarantined, protected_paths=input_paths
            )
            print(
                f"可用分檔 {available['shard_count']:,} 個｜"
                f"可用 {available['effective_decisions']:,} 筆"
            )
            print(
                f"隔離分檔 {quarantined['shard_count']:,} 個｜"
                f"隔離 {quarantined['effective_decisions']:,} 筆"
            )
            print(
                "總有效筆數重算：可用分檔筆數總和 "
                f"{sum(row['effective_decisions'] for row in available['shards']):,} "
                f"= 清單有效筆數 {available['effective_decisions']:,} "
                f"（一致：{sum(row['effective_decisions'] for row in available['shards']) == available['effective_decisions']}）"
            )
            print(f"可用清單：{available_path}")
            print(f"隔離清單：{quarantine_path}")
            if available["handoff_reconciled"] is False:
                print("警告：重新驗證後的可用分檔與既有 handoff 不一致，請重新交接。")
                return 1
            return 0
        if not args.dataset:
            raise ValueError("at least one dataset path is required unless --w13-split is used")
        dataset_paths = _expand_dataset_paths(args.dataset)
        reserved_seeds = list(args.reserved_seeds)
        if args.reserved_seeds_file is not None:
            reserved_seeds.extend(_load_reserved_seeds(args.reserved_seeds_file))
        if args.top_up and args.top_up_output is None:
            raise ValueError("--top-up requires --top-up-output")
        if not args.top_up and args.top_up_output is not None:
            raise ValueError("--top-up-output requires --top-up")
        opponent_weights = None
        if args.opponent_pool_config is not None:
            opponent_weights = json.loads(
                args.opponent_pool_config.read_text(encoding="utf-8")
            )
            if not isinstance(opponent_weights, dict):
                raise ValueError("opponent pool config must contain a JSON object")
        measured_rate, speed_source = _resolve_generation_rate(
            args.measured_decisions_per_hour,
            args.latest_batch_manifest,
        )
        report = validate_dataset(
            dataset_paths,
            max_errors=args.max_errors,
            measured_decisions_per_hour=measured_rate,
            target_decisions=args.target_decisions,
            reserved_seeds=reserved_seeds,
            teacher_version=args.teacher_version,
        )
        replay_report = None
        generated_files: tuple[Path, ...] = ()
        if args.top_up and report.remaining_decisions > 0:
            generated_files, report = top_up_dataset(
                dataset_paths,
                args.top_up_output,
                target_decisions=args.target_decisions,
                reserved_seeds=reserved_seeds,
                teacher_version=args.teacher_version,
                opponent_weights=opponent_weights,
                workers=args.top_up_workers,
                measured_decisions_per_hour=measured_rate,
            )
            if args.measured_decisions_per_hour is None and generated_files:
                latest_generated_manifest = next(
                    (
                        parent / "manifest.json"
                        for shard in reversed(generated_files)
                        for parent in (shard.parent, shard.parent.parent)
                        if (parent / "manifest.json").is_file()
                    ),
                    None,
                )
                if latest_generated_manifest is not None:
                    measured_rate, speed_source = _resolve_generation_rate(
                        None,
                        latest_generated_manifest,
                    )
                    report = replace(
                        report,
                        measured_decisions_per_hour=measured_rate,
                    )
        if args.replay_sample_games:
            replay_report = verify_sampled_replays(
                (*dataset_paths, *generated_files),
                sample_games=args.replay_sample_games,
                random_seed=args.replay_seed,
                teacher_version=args.teacher_version,
                reserved_seeds=reserved_seeds,
            )
        if args.handoff_report is not None and measured_rate is None:
            raise ValueError(
                "--handoff-report requires --latest-batch-manifest, "
                "--measured-decisions-per-hour, or newly generated top-up data"
            )
        handoff_data = None
        handoff_path = None
        if args.handoff_report is not None:
            handoff_data = build_handoff_report(
                (*dataset_paths, *generated_files),
                target_decisions=args.handoff_target_decisions,
                teacher_version=args.teacher_version,
                reserved_seeds=reserved_seeds,
                measured_decisions_per_hour=measured_rate,
                speed_source=speed_source,
                replay_report=replay_report,
            )
            handoff_path = write_handoff_report(
                args.handoff_report,
                handoff_data,
                protected_paths=(
                    *dataset_paths,
                    *((args.latest_batch_manifest,) if args.latest_batch_manifest else ()),
                    *generated_files,
                    *(
                        parent / "manifest.json"
                        for shard in generated_files
                        for parent in (shard.parent, shard.parent.parent)
                    ),
                ),
            )
        package_path = None
        if args.sample_package is not None:
            package_path = export_standard_sample_package(
                (*dataset_paths, *generated_files),
                args.sample_package,
                report,
                sample_games=args.sample_games,
            )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"驗證無法執行：{error}\n")

    print(
        f"掃描 {report.records:,} 筆決策、{report.games:,} 局；"
        f"錯誤 {report.error_count:,}。"
    )
    print(f"完整有效對局：{report.complete_games:,} 局")
    print(f"約定教師版本：{args.teacher_version}")
    print(
        f"跨檔重複決策鍵：{report.duplicate_decisions:,}；"
        f"與預留驗證集重疊 seed：{len(report.reserved_seed_overlaps):,}"
    )
    print(
        "有效決策筆數（(game_id, decision_id) 去重）："
        f"{report.effective_decisions:,} 筆"
    )
    print(
        f"目標 {report.target_decisions:,} 筆；"
        f"尚需 {report.remaining_decisions:,} 筆。"
    )
    if report.measured_decisions_per_hour is None:
        print(
            "未提供生成 benchmark；無法估算每小時有效產速與剩餘時間。"
            "請使用 --measured-decisions-per-hour。"
        )
    else:
        print(
            "實測有效產速："
            f"{report.measured_decisions_per_hour:,.2f} 筆/小時"
        )
        print(
            "預估補足至目標所需時間："
            f"{_format_hours(report.estimated_remaining_hours or 0.0)}"
        )
    if package_path is not None:
        print(f"標準樣本包：{package_path.resolve()}")
    if handoff_data is not None and handoff_path is not None:
        print(
            f"W13 交接：可讀正常檔 {handoff_data['readable_file_count']:,} 個；"
            f"隔離壞檔 {handoff_data['isolated_file_count']:,} 個"
        )
        print(
            f"總有效筆數 {handoff_data['effective_decisions']:,}；"
            f"距離目標尚缺 {handoff_data['remaining_decisions']:,} 筆"
        )
        print(
            "預估剩餘工時："
            f"{handoff_data['estimated_remaining_time'] or '無法估算'}"
        )
        print(f"交接報表：{handoff_path}")
    if replay_report is not None:
        print(
            f"教師重播抽樣：{replay_report.sampled_games:,} 局；"
            f"一致：{replay_report.verified_games:,} 局；"
            f"隔離分檔：{len(replay_report.quarantined_files):,} 個。"
        )
        for issue in replay_report.issues:
            print(
                f"[隔離檔] {issue.shard}；局 {issue.game_id}、seed {issue.seed}、"
                f"步號 {issue.step}（{issue.category}）：{issue.message}"
            )
            if issue.expected is not None or issue.actual is not None:
                print(f"  預期：{issue.expected!r}")
                print(f"  重播：{issue.actual!r}")
    if generated_files:
        print(f"整局補足分檔：{len(generated_files):,} 個")
        print(f"補足輸出目錄：{args.top_up_output.resolve()}")
    for issue in report.issues:
        location = f"line {issue.line}" if issue.line is not None else "dataset"
        if issue.game_id:
            location += f", game {issue.game_id}"
        print(f"[{location}] {issue.category}: {issue.message}")
        print(f"  修正建議：{issue.recommendation}")
    if report.error_count > len(report.issues):
        print(f"其餘 {report.error_count - len(report.issues):,} 個錯誤未列出。")
    if report.valid and (replay_report is None or not replay_report.issues):
        print(
            f"通過：動作皆屬於合法清單，觀測編碼為 {FEATURE_SIZE} 維，"
            f"規則版本 {RULESET_VERSION}、資料生成版本 {DATA_GEN_VERSION}，"
            "且每局都有完整結算。"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
