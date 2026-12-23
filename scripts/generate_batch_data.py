"""Generate streamed VLOG-BC-style JSONL data from the frozen Taiwanese rules engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.schemas import ActionType
from src.rules.opponent_pool import SEAT_NAMES, OpponentPool
from src.rules.game_result import GameResult
from src.rules.rule import RulesetConfig
from src.strategy.evaluation_game import play_round
from src.strategy.evaluation_plan import EvaluationGame, make_game_state
from src.strategy.interfaces import Decision, LegalActions, Observation
from src.strategy.data_generation_version import DATA_GEN_VERSION
from src.strategy.ruleset_validation import validate_ruleset_version
from src.rules.weighted_policy import WeightedPolicyWrapper

TEACHER_NAME = "WeightedPolicyWrapper"
TEACHER_VERSION = WeightedPolicyWrapper.strategy_version


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config must contain a JSON object")
    return data


def validate_positive_int(name: str, value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def validate_nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def validate_teacher_version(value: object) -> str:
    if value != TEACHER_VERSION:
        raise ValueError(
            f"unsupported teacher_version {value!r}; "
            f"this generator supports {TEACHER_VERSION!r}"
        )
    return TEACHER_VERSION


class BatchRecordingPolicy:
    """Record a seat's weighted Bot decisions and its game's full Bot lineup."""

    def __init__(
        self,
        game_id: str,
        seed: int,
        ruleset_version: str,
        bot_style: str,
        bot_styles: tuple[str, str, str, str],
        policy: WeightedPolicyWrapper,
        records: list[dict],
    ) -> None:
        validate_ruleset_version(ruleset_version)
        self.policy = policy
        self.game_id = game_id
        self.seed = seed
        self.ruleset_version = ruleset_version
        self.bot_style = bot_style
        self.bot_styles = bot_styles
        self.records = records

    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        actions = tuple(legal_actions)
        decision = self.policy.decide(observation, actions)
        if decision.action not in actions:
            raise ValueError(f"player {observation.seat} returned an illegal action")

        self.records.append({
            "data_gen_version": DATA_GEN_VERSION,
            "game_id": self.game_id,
            "decision_id": str(len(self.records)),
            "base_seed": self.seed,
            "bot_style": self.bot_style,
            "game_metadata": {
                "seat_names": list(SEAT_NAMES),
                "bot_styles": list(self.bot_styles),
            },
            "observation": _observation_dict(observation),
            "legal_actions": [_legal_action_dict(action) for action in actions],
            "action": _legal_action_dict(decision.action),
            "ruleset_version": self.ruleset_version,
            "strategy_version": self.policy.strategy_version,
        })
        return decision


def _reconcile_winning_records(records: list[dict], result: GameResult) -> list[dict]:
    winner_seats = set(result.winner_seats)
    filtered = [
        record
        for record in records
        if _action_type_value(record["action"].get("action")).lower() != "win"
        or record["observation"]["seat"] in winner_seats
    ]
    if not filtered and records:
        raise RuntimeError("reconciling winning records removed all decision records")
    if len(filtered) != len(records):
        for index, record in enumerate(filtered):
            record["decision_id"] = str(index)
        records[:] = filtered
    return records


def _attach_game_result(records: list[dict], result: GameResult) -> None:
    if not records:
        raise RuntimeError("completed game produced no decision records")
    records[-1]["game_metadata"]["terminal"] = {
        "completed": True,
        "decision_count": len(records),
        "result": result.to_dict(),
    }


def _action_type_value(value: object) -> str:
    if isinstance(value, ActionType):
        return value.value
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def _observation_dict(observation: Observation) -> dict:
    return {
        "hand": list(observation.hand),
        "melds": [
            [list(meld) for meld in player_melds]
            for player_melds in observation.melds
        ],
        "flowers": [list(player_flowers) for player_flowers in observation.flowers],
        "discards": [list(player_discards) for player_discards in observation.discards],
        "remaining_tiles": observation.remaining_tiles,
        "current_player": observation.current_player,
        "seat": observation.seat,
        "round_wind": observation.round_wind,
        "seat_wind": observation.seat_wind,
        "reserved_wall_tiles": observation.reserved_wall_tiles,
    }


def _legal_action_dict(action) -> dict:
    return {
        "id": action.id,
        "action": _action_type_value(action.action),
        "tile": action.tile,
        "tiles": list(action.tiles),
        "kong_type": action.kong_type,
    }


@dataclass(frozen=True)
class BatchIntegrityReport:
    games: int
    records: int
    seeds: tuple[int, ...]


class BatchIntegrityError(ValueError):
    """Raised when the generated shards fail their first integrity check."""


def _simulate_game_records(
    seed: int,
    config: RulesetConfig,
    opponent_pool: OpponentPool,
) -> list[dict]:
    state = make_game_state(EvaluationGame(seed, 0), config)
    bot_styles, policies = opponent_pool.create_policies(seed)
    records: list[dict] = []
    seat_policies = tuple(
        BatchRecordingPolicy(
            state.game_id,
            seed,
            config.ruleset_version,
            bot_styles[seat],
            bot_styles,
            policies[seat],
            records,
        )
        for seat in range(4)
    )
    result = play_round(state, seat_policies, config)
    try:
        state.assert_card_conservation(
            config.rule_mechanics.auto_flower_replacement,
            phase="after generated round",
        )
    except AssertionError as error:
        raise BatchIntegrityError(str(error)) from error
    _reconcile_winning_records(records, result)
    _attach_game_result(records, result)
    return records


def iter_game_records(
    num_games: int,
    base_seed: int,
    config: RulesetConfig | None = None,
    opponent_pool: OpponentPool | None = None,
) -> Iterator[dict]:
    num_games = validate_positive_int("num_games", num_games)
    base_seed = validate_nonnegative_int("base_seed", base_seed)
    config = config or RulesetConfig()
    validate_ruleset_version(config.ruleset_version)
    opponent_pool = opponent_pool or OpponentPool()

    for game_number in range(num_games):
        seed = base_seed + game_number
        yield from _simulate_game_records(seed, config, opponent_pool)


@dataclass(frozen=True)
class SimulationPerformance:
    games: int
    simulation_steps: int
    effective_decisions: int
    elapsed_seconds: float

    @property
    def steps_per_second(self) -> float:
        return self.simulation_steps / self.elapsed_seconds

    @property
    def decisions_per_hour(self) -> float:
        return self.effective_decisions / self.elapsed_seconds * 3600


def measure_simulation_performance(
    num_games: int,
    base_seed: int,
    config: RulesetConfig | None = None,
    opponent_pool: OpponentPool | None = None,
) -> SimulationPerformance:
    num_games = validate_positive_int("num_games", num_games)
    base_seed = validate_nonnegative_int("base_seed", base_seed)

    started_at = time.perf_counter()
    simulation_steps = 0
    effective_decisions = 0
    completed_games = 0
    for record in iter_game_records(num_games, base_seed, config, opponent_pool):
        simulation_steps += 1
        effective_decisions += 1
        if "terminal" in record["game_metadata"]:
            completed_games += 1
    elapsed_seconds = time.perf_counter() - started_at
    if elapsed_seconds <= 0:
        raise RuntimeError("simulation benchmark elapsed time must be positive")
    if completed_games != num_games:
        raise RuntimeError(
            f"simulation benchmark completed {completed_games} of {num_games} games"
        )

    return SimulationPerformance(
        games=completed_games,
        simulation_steps=simulation_steps,
        effective_decisions=effective_decisions,
        elapsed_seconds=elapsed_seconds,
    )


def _write_batch_partition(
    num_games: int | None,
    batch_size: int,
    base_seed: int,
    output_dir: str | Path,
    opponent_weights: Mapping[str, float] | None,
    target_decisions: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[Path], int]:
    if (num_games is None) == (target_decisions is None):
        raise ValueError("specify exactly one of num_games or target_decisions")
    if num_games is not None:
        num_games = validate_positive_int("num_games", num_games)
    if target_decisions is not None:
        target_decisions = validate_positive_int(
            "target_decisions",
            target_decisions,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = RulesetConfig()
    validate_ruleset_version(config.ruleset_version)
    opponent_pool = OpponentPool(opponent_weights)

    files: list[Path] = []
    batch_number = 0
    games_in_batch = 0
    games_written = 0
    decisions_written = 0
    stream = None

    try:
        while (
            (num_games is None or games_written < num_games)
            and (
                target_decisions is None
                or decisions_written < target_decisions
            )
        ):
            if games_in_batch == 0:
                batch_number += 1
                path = output_dir / f"vlog_bc_batch_{batch_number:06d}.jsonl"
                stream = path.open("x", encoding="utf-8", newline="\n")
                files.append(path)

            records = _simulate_game_records(
                base_seed + games_written,
                config,
                opponent_pool,
            )
            for record in records:
                stream.write(json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ) + "\n")

            games_written += 1
            decisions_written += len(records)
            games_in_batch += 1
            if progress_callback is not None and (
                games_in_batch == batch_size
                or (
                    target_decisions is not None
                    and decisions_written >= target_decisions
                )
            ):
                progress_callback(games_written, decisions_written)
            if games_in_batch == batch_size:
                stream.close()
                stream = None
                games_in_batch = 0
    finally:
        if stream is not None:
            stream.close()

    return files, games_written


def _write_batch_partition_worker(
    num_games: int,
    batch_size: int,
    base_seed: int,
    output_dir: str,
    opponent_weights: Mapping[str, float] | None,
) -> tuple[list[Path], int]:
    return _write_batch_partition(
        num_games,
        batch_size,
        base_seed,
        output_dir,
        opponent_weights,
    )


def validate_batch_integrity(
    files: Sequence[str | Path],
    expected_seeds: Iterable[int],
) -> BatchIntegrityReport:
    from scripts.validate_dataset import validate_dataset

    expected = tuple(expected_seeds)
    if len(expected) != len(set(expected)):
        raise ValueError("expected_seeds must be unique")
    if any(type(seed) is not int or seed < 0 for seed in expected):
        raise ValueError("expected_seeds must contain non-negative integers")

    paths = sorted(Path(path) for path in files)
    if not paths:
        raise BatchIntegrityError("完整性檢查失敗：沒有輸出檔案")

    games: dict[str, dict[str, object]] = {}
    seed_owners: dict[int, str] = {}
    records_seen = 0
    for path in paths:
        closed_game_ids: set[str] = set()
        current_game_id: str | None = None
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: 無效 JSON：{error}"
                    ) from error
                if not isinstance(record, dict):
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: 紀錄不是 JSON 物件"
                    )

                game_id = record.get("game_id")
                seed = record.get("base_seed")
                if not isinstance(game_id, str) or type(seed) is not int or seed < 0:
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: 局號或種子無效"
                    )
                if current_game_id != game_id:
                    if current_game_id is not None:
                        closed_game_ids.add(current_game_id)
                    if game_id in closed_game_ids:
                        raise BatchIntegrityError(
                            f"完整性檢查失敗：{path}:{line_number}: "
                            f"局 {game_id} 的紀錄不連續"
                        )
                    current_game_id = game_id

                previous_owner = seed_owners.setdefault(seed, game_id)
                if previous_owner != game_id:
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: "
                        f"種子 {seed} 重複用於 {previous_owner} 與 {game_id}"
                    )

                if game_id not in games:
                    games[game_id] = {
                        "seed": seed,
                        "path": path,
                        "count": 0,
                        "terminal": None,
                    }
                game = games[game_id]
                if game["seed"] != seed or game["path"] != path:
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: "
                        f"局 {game_id} 跨檔或使用多個種子"
                    )
                if game["terminal"] is not None:
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: "
                        f"局 {game_id} 在終局摘要後仍有紀錄"
                    )

                expected_decision_id = str(game["count"])
                if record.get("decision_id") != expected_decision_id:
                    raise BatchIntegrityError(
                        f"完整性檢查失敗：{path}:{line_number}: "
                        f"局 {game_id} 預期步數 {expected_decision_id}，"
                        f"實際為 {record.get('decision_id')!r}"
                    )
                game["count"] = int(game["count"]) + 1
                metadata = record.get("game_metadata")
                terminal = metadata.get("terminal") if isinstance(metadata, dict) else None
                if terminal is not None:
                    game["terminal"] = terminal
                records_seen += 1

    actual_seeds = set(seed_owners)
    expected_set = set(expected)
    missing_seeds = sorted(expected_set - actual_seeds)
    unexpected_seeds = sorted(actual_seeds - expected_set)
    if missing_seeds or unexpected_seeds:
        raise BatchIntegrityError(
            "完整性檢查失敗：種子範圍不符，"
            f"缺少 {missing_seeds}，多出 {unexpected_seeds}"
        )

    for game_id, game in games.items():
        terminal = game["terminal"]
        path = game["path"]
        count = game["count"]
        if (
            not isinstance(terminal, dict)
            or terminal.get("completed") is not True
            or terminal.get("decision_count") != count
        ):
            raise BatchIntegrityError(
                f"完整性檢查失敗：{path} 局 {game_id} 缺少完整終局或步數不符"
            )
        result = terminal.get("result")
        if not isinstance(result, dict):
            raise BatchIntegrityError(
                f"完整性檢查失敗：{path} 局 {game_id} 缺少結算結果"
            )
        if result.get("win_type") == "draw":
            deltas = result.get("score_delta")
            if (
                result.get("winner_seats") != []
                or result.get("loser_seat") is not None
                or not isinstance(deltas, dict)
                or any(type(delta) is not int or delta != 0 for delta in deltas.values())
            ):
                raise BatchIntegrityError(
                    f"完整性檢查失敗：{path} 局 {game_id} 流局結算資料不一致"
                )

    for path in paths:
        report = validate_dataset(path)
        if not report.valid:
            issue = report.issues[0]
            location = f"{path}:{issue.line}" if issue.line is not None else str(path)
            game = f" 局 {issue.game_id}" if issue.game_id else ""
            raise BatchIntegrityError(
                f"完整性檢查失敗：{location}{game}: {issue.category}: {issue.message}"
            )

    return BatchIntegrityReport(
        games=len(games),
        records=records_seen,
        seeds=tuple(sorted(actual_seeds)),
    )


def _write_generation_manifest(
    files: Sequence[Path],
    output_dir: Path,
    base_seed: int,
    num_games: int,
    opponent_weights: Mapping[str, float],
    teacher_version: str,
    generation_started_at: float,
    *,
    quarantined_games: Sequence[Mapping[str, object]] = (),
) -> dict:
    teacher = {"name": TEACHER_NAME, "version": teacher_version}
    weight_scale = max(
        weight for weight in opponent_weights.values() if weight > 0
    )
    scaled_weight_total = sum(
        weight / weight_scale
        for weight in opponent_weights.values()
        if weight > 0
    )
    style_proportions = {
        style: (weight / weight_scale) / scaled_weight_total
        for style, weight in opponent_weights.items()
    }
    shard_entries = []
    total_decisions = 0
    all_seeds: list[int] = []

    for path in files:
        relative_path = path.relative_to(output_dir).as_posix()
        digest = hashlib.sha256()
        game_index = []
        line_count = 0
        completed_games = 0
        lineups: Counter[tuple[str, ...]] = Counter()
        current_game_id = None

        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                digest.update(raw_line)
                record = json.loads(raw_line.decode("utf-8"))
                line_count += 1
                game_id = record["game_id"]
                if game_id != current_game_id:
                    current_game_id = game_id
                    game_metadata = record["game_metadata"]
                    game_index.append({
                        "game_id": game_id,
                        "seed": record["base_seed"],
                        "line": line_number,
                        "record_index": line_count - 1,
                    })
                    lineups[tuple(game_metadata["bot_styles"])] += 1
                if record["strategy_version"] != teacher_version:
                    raise BatchIntegrityError(
                        f"分檔教師版本不一致：{path}:{line_number}"
                    )
                terminal = record["game_metadata"].get("terminal")
                if terminal is not None:
                    completed_games += 1

        seeds = [game["seed"] for game in game_index]
        if not game_index:
            raise BatchIntegrityError(f"分檔不可為空：{path}")
        all_seeds.extend(seeds)
        shard_entry = {
            "file": relative_path,
            "metadata_file": path.with_suffix(".meta.json").relative_to(
                output_dir,
            ).as_posix(),
            "sha256": digest.hexdigest(),
            "seed_range": {"start": min(seeds), "end": max(seeds)},
            "complete_games": completed_games,
            "effective_decisions": line_count,
            "first_game": {
                **game_index[0],
                "file": relative_path,
            },
            "style_lineups": [
                {"bot_styles": list(styles), "games": count}
                for styles, count in sorted(lineups.items())
            ],
        }
        shard_metadata = {
            "teacher": teacher,
            "style_weights": dict(opponent_weights),
            "style_proportions": style_proportions,
            **shard_entry,
        }
        metadata_path = path.with_suffix(".meta.json")
        with metadata_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(shard_metadata, stream, ensure_ascii=False, indent=2)
            stream.write("\n")

        shard_entries.append(shard_entry)
        total_decisions += line_count

    if sum(entry["complete_games"] for entry in shard_entries) != num_games:
        raise BatchIntegrityError("Manifest 完整局數與預期局數不符")
    elapsed_seconds = time.perf_counter() - generation_started_at
    if elapsed_seconds <= 0:
        raise RuntimeError("batch generation elapsed time must be positive")
    quarantined_seed_values = [
        item["seed"]
        for item in quarantined_games
        if type(item.get("seed")) is int
    ]
    manifest_seed_values = [*all_seeds, *quarantined_seed_values]
    manifest = {
        "schema_version": 1,
        "data_gen_version": DATA_GEN_VERSION,
        "teacher": teacher,
        "style_weights": dict(opponent_weights),
        "style_proportions": style_proportions,
        "seed_range": {
            "start": min(manifest_seed_values),
            "end": max(manifest_seed_values),
        },
        "complete_games": num_games,
        "effective_decisions": total_decisions,
        "quarantined_games": [dict(item) for item in quarantined_games],
        "production": {
            "generation_elapsed_seconds": elapsed_seconds,
            "measured_effective_decisions_per_hour": (
                total_decisions / elapsed_seconds * 3600
            ),
        },
        "first_game": shard_entries[0]["first_game"],
        "shards": shard_entries,
    }
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, data: Mapping[str, object]) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_and_verify_previous_batch(
    manifest_path: Path,
) -> tuple[dict, list[dict], list[Path], set[int], int, int, bytes]:
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read continuation manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError("continuation manifest must contain a JSON object")
    if manifest.get("data_gen_version") != DATA_GEN_VERSION:
        raise ValueError("continuation manifest data_gen_version does not match")
    teacher = manifest.get("teacher")
    if not isinstance(teacher, dict):
        raise ValueError("continuation manifest is missing teacher metadata")
    teacher_version = validate_teacher_version(teacher.get("version"))
    if teacher.get("name") != TEACHER_NAME:
        raise ValueError(
            f"unsupported continuation teacher name: {teacher.get('name')!r}"
        )
    weights = manifest.get("style_weights")
    if not isinstance(weights, dict):
        raise ValueError("continuation manifest is missing style weights")
    OpponentPool(weights)
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("continuation manifest must list at least one shard")
    quarantined_games = manifest.get("quarantined_games", [])
    if not isinstance(quarantined_games, list):
        raise ValueError("continuation quarantined_games must be a list")

    root = manifest_path.parent.resolve()
    shard_paths: list[Path] = []
    seen_paths: set[str] = set()
    seen_game_ids: set[str] = set()
    seen_seeds: set[int] = set()
    total_records = 0
    total_games = 0

    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError("continuation manifest contains an invalid shard entry")
        relative_file = shard.get("file")
        expected_hash = shard.get("sha256")
        if (
            not isinstance(relative_file, str)
            or not relative_file
            or not isinstance(expected_hash, str)
            or len(expected_hash) != 64
        ):
            raise ValueError("continuation shard file or SHA-256 is invalid")
        path = (root / relative_file).resolve()
        if root not in path.parents:
            raise ValueError(f"continuation shard escapes manifest directory: {relative_file}")
        normalized_path = path.relative_to(root).as_posix()
        if normalized_path in seen_paths:
            raise ValueError(f"continuation manifest repeats shard: {relative_file}")
        seen_paths.add(normalized_path)
        actual_hash = _sha256_file(path)
        if actual_hash != expected_hash:
            raise BatchIntegrityError(
                f"舊分檔 SHA-256 不符：{path}（manifest={expected_hash}, actual={actual_hash}）"
            )

        shard_games = 0
        shard_records = 0
        shard_seeds: set[int] = set()
        current_game_id: str | None = None
        current_seed: int | None = None
        current_decisions = 0
        terminal_seen = False
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise BatchIntegrityError(
                        f"舊分檔 JSON 無效：{path}:{line_number}: {error}"
                    ) from error
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("game_id"), str)
                    or type(record.get("base_seed")) is not int
                    or record["base_seed"] < 0
                    or record.get("strategy_version") != teacher_version
                ):
                    raise BatchIntegrityError(
                        f"舊分檔欄位或教師版本無效：{path}:{line_number}"
                    )
                game_id = record["game_id"]
                seed = record["base_seed"]
                if game_id != current_game_id:
                    if current_game_id is not None and not terminal_seen:
                        raise BatchIntegrityError(
                            f"舊分檔牌局缺少末尾結算：{path} 局 {current_game_id}"
                        )
                    if game_id in seen_game_ids:
                        raise BatchIntegrityError(
                            f"舊分檔局號重複：{game_id}"
                        )
                    if seed in seen_seeds:
                        raise BatchIntegrityError(
                            f"舊分檔 seed 重複：{seed}"
                        )
                    seen_game_ids.add(game_id)
                    seen_seeds.add(seed)
                    shard_seeds.add(seed)
                    current_game_id = game_id
                    current_seed = seed
                    current_decisions = 0
                    terminal_seen = False
                    shard_games += 1
                if terminal_seen:
                    raise BatchIntegrityError(
                        f"舊分檔終局摘要後仍有紀錄：{path}:{line_number}"
                    )
                if seed != current_seed or record.get("decision_id") != str(current_decisions):
                    raise BatchIntegrityError(
                        f"舊分檔 seed 或決策序號不連續：{path}:{line_number}"
                    )
                current_decisions += 1
                shard_records += 1
                metadata = record.get("game_metadata")
                terminal = metadata.get("terminal") if isinstance(metadata, dict) else None
                if terminal is not None:
                    if (
                        not isinstance(terminal, dict)
                        or terminal.get("completed") is not True
                        or terminal.get("decision_count") != current_decisions
                    ):
                        raise BatchIntegrityError(
                            f"舊分檔終局狀態無效：{path}:{line_number}"
                        )
                    terminal_seen = True
        if current_game_id is None or not terminal_seen:
            raise BatchIntegrityError(f"舊分檔最後一局未完整結束：{path}")
        if (
            shard.get("complete_games") != shard_games
            or shard.get("effective_decisions") != shard_records
            or shard.get("seed_range") != {
                "start": min(shard_seeds),
                "end": max(shard_seeds),
            }
        ):
            raise BatchIntegrityError(f"舊分檔 Manifest 統計不符：{path}")
        shard_paths.append(path)
        total_games += shard_games
        total_records += shard_records

    for item in quarantined_games:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("game_id"), str)
            or type(item.get("seed")) is not int
            or item["seed"] < 0
        ):
            raise ValueError("continuation manifest has an invalid quarantined game")
        if item["game_id"] in seen_game_ids or item["seed"] in seen_seeds:
            raise BatchIntegrityError(
                "quarantined game identity or seed duplicates a normal shard"
            )
        seen_game_ids.add(item["game_id"])
        seen_seeds.add(item["seed"])

    if (
        manifest.get("complete_games") != total_games
        or manifest.get("effective_decisions") != total_records
    ):
        raise BatchIntegrityError("舊批次 Manifest 總局數或有效決策數不符")
    manifest["teacher"] = {"name": teacher["name"], "version": teacher_version}
    return (
        manifest,
        shards,
        shard_paths,
        seen_seeds,
        total_games,
        total_records,
        manifest_bytes,
    )


def continue_batch_data(
    manifest_path: str | Path,
    target_decisions: int,
    batch_size: int,
    *,
    workers: int = 1,
    num_games: int | None = None,
    opponent_weights: Mapping[str, float] | None = None,
    teacher_version: str | None = None,
) -> tuple[list[Path], dict]:
    target_decisions = validate_positive_int("target_decisions", target_decisions)
    batch_size = validate_positive_int("batch_size", batch_size)
    workers = validate_positive_int("workers", workers)
    if num_games is not None:
        num_games = validate_positive_int("num_games", num_games)

    manifest_path = Path(manifest_path).resolve()
    (
        manifest,
        old_shards,
        old_paths,
        old_seeds,
        old_games,
        old_decisions,
        old_manifest_bytes,
    ) = _load_and_verify_previous_batch(manifest_path)
    old_hashes = {
        path: entry["sha256"]
        for path, entry in zip(old_paths, old_shards)
    }
    teacher = manifest["teacher"]
    expected_teacher = validate_teacher_version(
        teacher_version if teacher_version is not None else teacher["version"]
    )
    if expected_teacher != teacher["version"]:
        raise ValueError("requested teacher version differs from previous manifest")
    stored_weights = manifest["style_weights"]
    pool = OpponentPool(stored_weights)
    if opponent_weights is not None:
        requested_pool = OpponentPool(opponent_weights)
        if dict(requested_pool.weights) != dict(pool.weights):
            raise ValueError("requested style weights differ from previous manifest")

    if old_decisions >= target_decisions:
        return [], manifest
    if num_games is None:
        if old_games < 1:
            raise ValueError("cannot estimate continuation games from an empty manifest")
        average_decisions = old_decisions / old_games
        num_games = max(
            1,
            (target_decisions - old_decisions + int(average_decisions) - 1)
            // max(1, int(average_decisions)),
        )
    base_seed = max(old_seeds) + 1
    output_root = manifest_path.parent
    staging_dir = output_root / f".continuation-staging-{uuid.uuid4().hex}"
    staging_dir.mkdir()
    promoted: list[Path] = []
    batch_folder: Path | None = None
    manifest_committed = False

    try:
        staged_files = generate_batch_data(
            num_games,
            batch_size,
            base_seed,
            staging_dir,
            opponent_pool=pool,
            workers=workers,
            teacher_version=expected_teacher,
        )
        staged_manifest = json.loads(
            (staging_dir / "manifest.json").read_text(encoding="utf-8")
        )
        staged_seeds = {
            seed
            for entry in staged_manifest["shards"]
            for seed in range(
                entry["seed_range"]["start"],
                entry["seed_range"]["end"] + 1,
            )
        }
        if old_seeds & staged_seeds:
            raise BatchIntegrityError(
                f"新舊分檔 seed 交集不為空：{sorted(old_seeds & staged_seeds)}"
            )
        if staged_seeds != set(range(base_seed, base_seed + num_games)):
            raise BatchIntegrityError("新批次 seed 未形成預期的全新連續區間")

        continuation_number = 1
        existing_names = {
            Path(entry["file"]).parts[0]
            for entry in old_shards
            if isinstance(entry, dict) and isinstance(entry.get("file"), str)
        }
        while (
            f"continuation_{continuation_number:06d}" in existing_names
            or (output_root / f"continuation_{continuation_number:06d}").exists()
        ):
            continuation_number += 1
        batch_folder_name = f"continuation_{continuation_number:06d}"
        batch_folder = output_root / batch_folder_name
        batch_folder.mkdir()

        appended_shards = []
        for staged_entry in staged_manifest["shards"]:
            staged_relative = Path(staged_entry["file"])
            staged_file = staging_dir / staged_relative
            final_relative = Path(batch_folder_name) / staged_relative
            final_file = output_root / final_relative
            final_file.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_file, final_file)
            promoted.append(final_file)
            if _sha256_file(final_file) != staged_entry["sha256"]:
                raise BatchIntegrityError(
                    f"新分檔移入正式目錄後雜湊不符：{final_file}"
                )

            final_meta_relative = Path(batch_folder_name) / Path(
                staged_entry["metadata_file"],
            )
            final_meta_file = output_root / final_meta_relative
            final_meta_file.parent.mkdir(parents=True, exist_ok=True)
            staged_meta = json.loads(
                (staging_dir / staged_entry["metadata_file"]).read_text(
                    encoding="utf-8",
                )
            )
            final_entry = dict(staged_entry)
            final_entry["file"] = final_relative.as_posix()
            final_entry["metadata_file"] = final_meta_relative.as_posix()
            final_entry["first_game"] = {
                **staged_entry["first_game"],
                "file": final_relative.as_posix(),
            }
            staged_meta.update({
                "file": final_entry["file"],
                "metadata_file": final_entry["metadata_file"],
                "first_game": final_entry["first_game"],
            })
            _atomic_write_json(final_meta_file, staged_meta)
            appended_shards.append(final_entry)

        for path, expected_hash in old_hashes.items():
            if _sha256_file(path) != expected_hash:
                raise BatchIntegrityError(f"續產期間舊分檔雜湊改變：{path}")
        if manifest_path.read_bytes() != old_manifest_bytes:
            raise BatchIntegrityError("續產期間舊 Manifest 已被其他程序修改")

        combined_shards = [*old_shards, *appended_shards]
        all_seeds = old_seeds | staged_seeds
        if len(all_seeds) != len(old_seeds) + len(staged_seeds):
            raise BatchIntegrityError("新舊分檔 seed 交集不為空")
        updated_manifest = dict(manifest)
        updated_manifest.update({
            "seed_range": {"start": min(all_seeds), "end": max(all_seeds)},
            "complete_games": old_games + num_games,
            "effective_decisions": old_decisions + staged_manifest["effective_decisions"],
            "production": staged_manifest["production"],
            "first_game": manifest["first_game"],
            "shards": combined_shards,
        })
        shutil.rmtree(staging_dir)
        _atomic_write_json(manifest_path, updated_manifest)
        manifest_committed = True
        return promoted, updated_manifest
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        if (
            batch_folder is not None
            and batch_folder.exists()
            and not manifest_committed
        ):
            shutil.rmtree(batch_folder)


def _generate_batch(
    num_games: int | None,
    batch_size: int,
    base_seed: int,
    output_dir: str | Path,
    opponent_pool: OpponentPool | None = None,
    *,
    workers: int = 1,
    teacher_version: str = TEACHER_VERSION,
    target_decisions: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[Path], dict]:
    if (num_games is None) == (target_decisions is None):
        raise ValueError("specify exactly one of num_games or target_decisions")
    if num_games is not None:
        num_games = validate_positive_int("num_games", num_games)
    if target_decisions is not None:
        target_decisions = validate_positive_int(
            "target_decisions",
            target_decisions,
        )
    batch_size = validate_positive_int("batch_size", batch_size)
    base_seed = validate_nonnegative_int("base_seed", base_seed)
    workers = validate_positive_int("workers", workers)
    teacher_version = validate_teacher_version(teacher_version)
    if target_decisions is not None and workers != 1:
        raise ValueError(
            "target-based generation requires --workers 1 so it stops "
            "after the first complete game that reaches the target"
        )

    output_dir = Path(output_dir)
    if target_decisions is not None and output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError("target generation output_dir must be a directory")
        if any(output_dir.iterdir()):
            raise ValueError(
                "target generation output_dir must be empty to avoid mixing datasets"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    opponent_pool = opponent_pool or OpponentPool()
    weights = dict(opponent_pool.weights)
    generation_started_at = time.perf_counter()
    files: list[Path] = []
    completed_games = 0
    worker_count = min(workers, num_games) if num_games is not None else 1
    if worker_count == 1:
        files, completed_games = _write_batch_partition(
            num_games,
            batch_size,
            base_seed,
            output_dir,
            weights,
            target_decisions,
            progress_callback,
        )
    else:
        assert num_games is not None
        base_games, remainder = divmod(num_games, worker_count)
        partitions = []
        next_seed = base_seed
        for worker_number in range(worker_count):
            worker_games = base_games + (
                1 if worker_number < remainder else 0
            )
            worker_output = output_dir / f"worker_{worker_number + 1:03d}"
            partitions.append((
                worker_games,
                batch_size,
                next_seed,
                str(worker_output),
                weights,
            ))
            next_seed += worker_games

        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(_write_batch_partition_worker, *partition)
                for partition in partitions
            ]
            for future in futures:
                partition_files, partition_games = future.result()
                files.extend(partition_files)
                completed_games += partition_games

    integrity = validate_batch_integrity(
        files,
        range(base_seed, base_seed + completed_games),
    )
    if num_games is not None and completed_games != num_games:
        raise BatchIntegrityError(
            f"generated {completed_games} of {num_games} requested games"
        )
    if (
        target_decisions is not None
        and integrity.records < target_decisions
    ):
        raise BatchIntegrityError(
            "unique effective decisions did not reach target: "
            f"{integrity.records} < {target_decisions}"
        )
    manifest = _write_generation_manifest(
        files,
        output_dir,
        base_seed,
        completed_games,
        weights,
        teacher_version,
        generation_started_at,
    )
    return files, manifest


def generate_batch_data(
    num_games: int,
    batch_size: int,
    base_seed: int,
    output_dir: str | Path,
    opponent_pool: OpponentPool | None = None,
    *,
    workers: int = 1,
    teacher_version: str = TEACHER_VERSION,
) -> list[Path]:
    files, _ = _generate_batch(
        num_games,
        batch_size,
        base_seed,
        output_dir,
        opponent_pool,
        workers=workers,
        teacher_version=teacher_version,
    )
    return files


def generate_batch_to_decisions(
    target_decisions: int,
    batch_size: int,
    base_seed: int,
    output_dir: str | Path,
    opponent_pool: OpponentPool | None = None,
    *,
    workers: int = 1,
    teacher_version: str = TEACHER_VERSION,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[Path], dict]:
    return _generate_batch(
        None,
        batch_size,
        base_seed,
        output_dir,
        opponent_pool,
        workers=workers,
        teacher_version=teacher_version,
        target_decisions=target_decisions,
        progress_callback=progress_callback,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批次產出台麻 VLOG-BC 訓練資料")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s DATA_GEN_VERSION {DATA_GEN_VERSION}",
    )
    parser.add_argument("--config", type=Path, help="JSON 設定檔")
    parser.add_argument(
        "--opponent-pool-config",
        type=Path,
        help="JSON 對手權重設定檔（style: weight）",
    )
    parser.add_argument(
        "--teacher-version",
        help=f"共同教師版本（目前支援 {TEACHER_VERSION}）",
    )
    parser.add_argument("--num-games", "--num_games", dest="num_games", type=int)
    parser.add_argument(
        "--target-decisions",
        type=int,
        help=(
            "按完整牌局持續生成，直到唯一有效決策筆數達標；"
            "此模式要求 --workers 1"
        ),
    )
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int)
    parser.add_argument("--base-seed", "--base_seed", dest="base_seed", type=int)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=Path)
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="從既有 manifest.json 驗證舊分檔並接續產生",
    )
    parser.add_argument(
        "--continue-to-decisions",
        type=int,
        default=10_000_000,
        help="續產後的有效決策總目標（預設 10,000,000）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="並行生成程序數；大於 1 時各 worker 使用獨立種子區段與子目錄",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="使用固定種子模擬並輸出效能指標，不寫入資料檔",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    configured_target = config.get("target_decisions")
    if args.target_decisions is not None or configured_target is not None:
        try:
            if args.continue_from is not None:
                raise ValueError(
                    "--target-decisions cannot be combined with --continue-from; "
                    "use --continue-to-decisions for continuation"
                )
            if args.num_games is not None or "num_games" in config:
                raise ValueError(
                    "--target-decisions cannot be combined with --num-games"
                )
            if args.benchmark:
                raise ValueError("--benchmark cannot be combined with --target-decisions")
            target_decisions = (
                args.target_decisions
                if args.target_decisions is not None
                else configured_target
            )
            batch_size = (
                args.batch_size
                if args.batch_size is not None
                else config.get("batch_size", 10)
            )
            base_seed = (
                args.base_seed
                if args.base_seed is not None
                else config.get("base_seed", 0)
            )
            output_dir = (
                args.output_dir
                if args.output_dir is not None
                else config.get("output_dir", "data/raw_million_shards")
            )
            workers = (
                args.workers
                if args.workers is not None
                else config.get("workers", 1)
            )
            teacher_version = (
                args.teacher_version
                if args.teacher_version is not None
                else config.get("teacher_version", TEACHER_VERSION)
            )
            opponent_weights = config.get("opponent_pool")
            if args.opponent_pool_config is not None:
                opponent_weights = load_config(args.opponent_pool_config)
            if opponent_weights is not None and not isinstance(opponent_weights, dict):
                raise ValueError("opponent_pool must be a JSON object of style weights")
            pool = OpponentPool(opponent_weights)

            def report_target_progress(games: int, decisions: int) -> None:
                print(
                    f"生成進度：{decisions:,} / {target_decisions:,} 筆有效決策"
                    f"（{games:,} 局）",
                    flush=True,
                )

            files, manifest = generate_batch_to_decisions(
                target_decisions,
                batch_size,
                base_seed,
                Path(output_dir),
                opponent_pool=pool,
                workers=workers,
                teacher_version=teacher_version,
                progress_callback=report_target_progress,
            )
        except (OSError, ValueError, BatchIntegrityError, json.JSONDecodeError) as error:
            parser.exit(1, f"{error}\n")

        print(
            f"已產生 {manifest['complete_games']:,} 局、"
            f"{manifest['effective_decisions']:,} 筆唯一有效決策："
            f"{Path(output_dir).resolve()}"
        )
        print(
            f"目標 {target_decisions:,} 筆；"
            f"完整局補足超收 {manifest['effective_decisions'] - target_decisions:,} 筆"
        )
        print(f"輸出分片：{len(files)} 個 .jsonl 檔案")
        print(f"共同教師：{TEACHER_NAME} {manifest['teacher']['version']}")
        print(f"Manifest：{(Path(output_dir) / 'manifest.json').resolve()}")
        return 0

    if args.continue_from is not None:
        try:
            batch_size = (
                args.batch_size
                if args.batch_size is not None
                else config.get("batch_size", 10)
            )
            workers = (
                args.workers
                if args.workers is not None
                else config.get("workers", 1)
            )
            target_decisions = config.get(
                "continue_to_decisions",
                args.continue_to_decisions,
            )
            manifest_path = args.continue_from.resolve()
            if (
                args.output_dir is not None
                and args.output_dir.resolve() != manifest_path.parent
            ):
                raise ValueError(
                    "--output-dir must be the same directory as --continue-from manifest"
                )
            opponent_weights = (
                load_config(args.opponent_pool_config)
                if args.opponent_pool_config is not None
                else config.get("opponent_pool")
            )
            teacher_version = (
                args.teacher_version
                if args.teacher_version is not None
                else config.get("teacher_version")
            )
            if args.benchmark:
                raise ValueError("--benchmark cannot be combined with --continue-from")
            if args.base_seed is not None:
                raise ValueError(
                    "--base-seed cannot be used with --continue-from; "
                    "the next unused seed is selected from the manifest"
                )
            files, manifest = continue_batch_data(
                manifest_path,
                target_decisions,
                batch_size,
                workers=workers,
                num_games=args.num_games,
                opponent_weights=opponent_weights,
                teacher_version=teacher_version,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            parser.exit(1, f"{error}\n")

        print(f"已接續完成：{manifest_path.parent}")
        print(f"新增分檔：{len(files)} 個")
        print(
            f"總完整局數：{manifest['complete_games']:,}；"
            f"總有效決策筆數：{manifest['effective_decisions']:,}"
        )
        print(
            f"教師：{manifest['teacher']['name']} "
            f"{manifest['teacher']['version']}"
        )
        print(f"Manifest：{manifest_path}")
        return 0

    num_games = args.num_games if args.num_games is not None else config.get("num_games", 100)
    batch_size = args.batch_size if args.batch_size is not None else config.get("batch_size", 10)
    base_seed = args.base_seed if args.base_seed is not None else config.get("base_seed", 0)
    output_dir = args.output_dir if args.output_dir is not None else config.get("output_dir", "data/batch_vlog_bc")
    workers = args.workers if args.workers is not None else config.get("workers", 1)
    teacher_version = (
        args.teacher_version
        if args.teacher_version is not None
        else config.get("teacher_version", TEACHER_VERSION)
    )
    opponent_weights = config.get("opponent_pool")

    try:
        num_games = validate_positive_int("num_games", num_games)
        batch_size = validate_positive_int("batch_size", batch_size)
        base_seed = validate_nonnegative_int("base_seed", base_seed)
        workers = validate_positive_int("workers", workers)
        teacher_version = validate_teacher_version(teacher_version)
        if args.opponent_pool_config is not None:
            opponent_weights = load_config(args.opponent_pool_config)
        if opponent_weights is not None and not isinstance(opponent_weights, dict):
            raise ValueError("opponent_pool must be a JSON object of style weights")
        pool = OpponentPool(opponent_weights)
        if args.benchmark:
            performance = measure_simulation_performance(
                num_games,
                base_seed,
                opponent_pool=pool,
            )
            print(f"模擬對局：{performance.games} 局")
            print(f"模擬步數：{performance.simulation_steps} 步")
            print(f"有效決策筆數：{performance.effective_decisions} 筆")
            print(f"每秒模擬步數：{performance.steps_per_second:.2f} 步/秒")
            print(
                "每小時可產出的有效決策筆數："
                f"{performance.decisions_per_hour:.2f} 筆/小時"
            )
            return 0
        files = generate_batch_data(
            num_games,
            batch_size,
            base_seed,
            Path(output_dir),
            opponent_pool=pool,
            workers=workers,
            teacher_version=teacher_version,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"{error}\n")

    print(f"已產生 {num_games} 局：{Path(output_dir).resolve()}")
    print(f"輸出分片：{len(files)} 個 .jsonl 檔案")
    print(f"完整性檢查：通過（{num_games} 局，{workers} 個 worker）")
    print(f"資料生成版本：{DATA_GEN_VERSION}")
    print(f"共同教師：{TEACHER_NAME} {teacher_version}")
    print(f"Manifest：{(Path(output_dir) / 'manifest.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
