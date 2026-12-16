import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.generate_batch_data import (
    BatchIntegrityError,
    _atomic_write_json,
    continue_batch_data,
    generate_batch_data,
    generate_batch_to_decisions,
    iter_game_records,
    load_config,
    main,
    measure_simulation_performance,
    validate_batch_integrity,
    validate_positive_int,
)
from src.rules.opponent_pool import OpponentPool


def test_batch_data_writes_game_shards_with_required_fields(tmp_path):
    files = generate_batch_data(2, 1, 7, tmp_path)

    assert len(files) == 2
    records = []
    for path in files:
        assert path.name.endswith(".jsonl")
        for line in path.read_text(encoding="utf-8").splitlines():
            records.append(json.loads(line))

    assert records
    required = {"observation", "legal_actions", "action", "ruleset_version"}
    for record in records:
        assert required <= record.keys()
        observation = record["observation"]
        assert {
            "hand",
            "melds",
            "flowers",
            "discards",
            "round_wind",
            "seat_wind",
            "reserved_wall_tiles",
        } <= observation.keys()
        assert record["ruleset_version"]
        assert record["legal_actions"]


def test_manifest_and_shard_metadata_are_traceable_and_index_first_game(tmp_path):
    files = generate_batch_data(
        2,
        2,
        701,
        tmp_path,
        opponent_pool=OpponentPool({"balanced": 3, "aggressive": 1}),
        teacher_version="baseline_style_wrapper_v1",
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    shard = manifest["shards"][0]
    metadata_path = tmp_path / shard["metadata_file"]
    shard_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in files[0].read_text(encoding="utf-8").splitlines()
    ]
    first_game = manifest["first_game"]
    indexed_record = json.loads(
        (tmp_path / first_game["file"])
        .read_text(encoding="utf-8")
        .splitlines()[first_game["line"] - 1]
    )

    assert manifest["teacher"] == {
        "name": "WeightedPolicyWrapper",
        "version": records[0]["strategy_version"],
    }
    assert manifest["style_weights"] == {"balanced": 3, "aggressive": 1}
    assert manifest["style_proportions"] == {"balanced": 0.75, "aggressive": 0.25}
    assert manifest["seed_range"] == {"start": 701, "end": 702}
    assert manifest["complete_games"] == 2
    assert manifest["effective_decisions"] == len(records)
    assert manifest["production"]["generation_elapsed_seconds"] > 0
    assert manifest["production"]["measured_effective_decisions_per_hour"] > 0
    assert shard["seed_range"] == {"start": 701, "end": 702}
    assert shard["complete_games"] == 2
    assert shard["effective_decisions"] == len(records)
    assert shard["sha256"] == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert shard_metadata["sha256"] == shard["sha256"]
    assert shard_metadata["teacher"] == manifest["teacher"]
    assert shard_metadata["style_weights"] == manifest["style_weights"]
    assert indexed_record["game_id"] == first_game["game_id"]
    assert indexed_record["base_seed"] == first_game["seed"]
    assert first_game["line"] == 1


def test_target_generation_stops_after_whole_game_and_reaches_unique_decisions(
    tmp_path,
):
    target = 1
    files, manifest = generate_batch_to_decisions(
        target,
        1,
        735,
        tmp_path / "million",
        opponent_pool=OpponentPool({"balanced": 1}),
    )

    report = validate_batch_integrity(
        files,
        range(
            manifest["seed_range"]["start"],
            manifest["seed_range"]["end"] + 1,
        ),
    )
    records = [
        json.loads(line)
        for path in files
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    assert manifest["effective_decisions"] >= target
    assert manifest["effective_decisions"] == report.records
    assert manifest["complete_games"] == report.games == 1
    assert all(record["game_metadata"].get("terminal") is None for record in records[:-1])
    assert records[-1]["game_metadata"]["terminal"]["completed"] is True
    assert manifest["shards"][0]["effective_decisions"] == len(records)


def test_target_generation_requires_empty_output_and_one_worker(tmp_path):
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    (output_dir / "keep.txt").write_text("unchanged", encoding="utf-8")

    with pytest.raises(ValueError, match="must be empty"):
        generate_batch_to_decisions(1, 1, 736, output_dir)
    with pytest.raises(ValueError, match="requires --workers 1"):
        generate_batch_to_decisions(1, 1, 736, tmp_path / "parallel", workers=2)


def test_target_generation_cli_records_reached_decision_total(tmp_path, capsys):
    output_dir = tmp_path / "raw_million_shards"

    assert main([
        "--target-decisions",
        "1",
        "--batch-size",
        "1",
        "--base-seed",
        "737",
        "--output-dir",
        str(output_dir),
    ]) == 0

    manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["effective_decisions"] >= 1
    assert manifest["complete_games"] == 1
    assert "唯一有效決策" in capsys.readouterr().out


def test_generation_rejects_a_teacher_version_not_implemented(tmp_path):
    with pytest.raises(ValueError, match="unsupported teacher_version"):
        generate_batch_data(
            1,
            1,
            7,
            tmp_path,
            teacher_version="unknown",
        )


def test_continuation_appends_new_seed_range_and_preserves_old_hashes(tmp_path):
    files = generate_batch_data(
        2,
        1,
        4100,
        tmp_path,
        opponent_pool=OpponentPool({"balanced": 2, "aggressive": 1}),
    )
    manifest_path = tmp_path / "manifest.json"
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_hashes = {
        entry["file"]: hashlib.sha256((tmp_path / entry["file"]).read_bytes()).hexdigest()
        for entry in original_manifest["shards"]
    }

    new_files, updated = continue_batch_data(
        manifest_path,
        original_manifest["effective_decisions"] + 1,
        1,
    )

    assert new_files
    assert updated["teacher"] == original_manifest["teacher"]
    assert updated["style_weights"] == original_manifest["style_weights"]
    assert updated["production"]["measured_effective_decisions_per_hour"] > 0
    assert updated["effective_decisions"] > original_manifest["effective_decisions"]
    old_entries = updated["shards"][:len(original_manifest["shards"])]
    assert {entry["file"]: entry["sha256"] for entry in old_entries} == {
        entry["file"]: entry["sha256"] for entry in original_manifest["shards"]
    }
    new_seeds = {
        json.loads(line)["base_seed"]
        for path in new_files
        for line in path.read_text(encoding="utf-8").splitlines()
    }
    old_seeds = {
        json.loads(line)["base_seed"]
        for path in files
        for line in path.read_text(encoding="utf-8").splitlines()
    }
    assert not old_seeds & new_seeds
    assert min(new_seeds) == max(old_seeds) + 1
    for relative_path, expected_hash in old_hashes.items():
        assert hashlib.sha256((tmp_path / relative_path).read_bytes()).hexdigest() == expected_hash
    for path in new_files:
        entry = next(
            item for item in updated["shards"]
            if (tmp_path / item["file"]).resolve() == path.resolve()
        )
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_continuation_skips_seeds_recorded_for_quarantined_games(tmp_path):
    generate_batch_data(1, 1, 4400, tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["quarantined_games"] = [{
        "game_id": "quarantined_4401",
        "seed": 4401,
        "reason": ["invalid terminal result"],
    }]
    manifest["seed_range"] = {"start": 4400, "end": 4401}
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False),
        encoding="utf-8",
    )

    new_files, updated = continue_batch_data(
        manifest_path,
        manifest["effective_decisions"] + 1,
        1,
    )

    new_seeds = {
        json.loads(line)["base_seed"]
        for path in new_files
        for line in path.read_text(encoding="utf-8").splitlines()
    }
    assert new_seeds == {4402}
    assert updated["quarantined_games"] == manifest["quarantined_games"]
    assert updated["seed_range"] == {"start": 4400, "end": 4402}


def test_failed_continuation_does_not_change_manifest_or_publish_shards(
    tmp_path,
    monkeypatch,
):
    generate_batch_data(1, 1, 4200, tmp_path)
    manifest_path = tmp_path / "manifest.json"
    old_manifest_bytes = manifest_path.read_bytes()

    def fail_generation(*args, **kwargs):
        raise RuntimeError("injected generation failure")

    monkeypatch.setattr("scripts.generate_batch_data.generate_batch_data", fail_generation)
    with pytest.raises(RuntimeError, match="injected generation failure"):
        continue_batch_data(manifest_path, 1_000_000, 1)

    assert manifest_path.read_bytes() == old_manifest_bytes
    manifest = json.loads(old_manifest_bytes)
    assert not any(
        entry["file"].startswith("continuation_")
        for entry in manifest["shards"]
    )
    assert not list(tmp_path.glob(".continuation-staging-*"))
    assert not list(tmp_path.glob("continuation_*"))


def test_continuation_cli_reaches_requested_total_target(tmp_path, capsys):
    generate_batch_data(1, 1, 4250, tmp_path)
    manifest_path = tmp_path / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = original["effective_decisions"] + 1

    assert main([
        "--continue-from",
        str(manifest_path),
        "--continue-to-decisions",
        str(target),
        "--batch-size",
        "1",
    ]) == 0

    output = capsys.readouterr().out
    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["effective_decisions"] >= target
    assert "已接續完成" in output


def test_manifest_is_not_updated_if_atomic_commit_fails(tmp_path, monkeypatch):
    generate_batch_data(1, 1, 4300, tmp_path)
    manifest_path = tmp_path / "manifest.json"
    old_manifest_bytes = manifest_path.read_bytes()
    existing_decisions = json.loads(old_manifest_bytes)["effective_decisions"]
    original_write_json = _atomic_write_json

    def fail_manifest_write(path, data):
        if path == manifest_path:
            raise OSError("injected manifest commit failure")
        original_write_json(path, data)

    monkeypatch.setattr(
        "scripts.generate_batch_data._atomic_write_json",
        fail_manifest_write,
    )
    with pytest.raises(OSError, match="injected manifest commit failure"):
        continue_batch_data(
            manifest_path,
            existing_decisions + 1,
            1,
        )

    assert manifest_path.read_bytes() == old_manifest_bytes
    assert not list(tmp_path.glob("continuation_*"))


def test_json_config_and_validation(tmp_path):
    config = tmp_path / "batch.json"
    config.write_text(json.dumps({
        "num_games": 3,
        "batch_size": 2,
        "base_seed": 11,
        "output_dir": "data/test",
    }), encoding="utf-8")

    assert load_config(config)["base_seed"] == 11
    with pytest.raises(ValueError, match="positive"):
        validate_positive_int("num_games", 0)


def test_performance_metrics_and_fixed_seed_replay_are_deterministic(monkeypatch):
    times = iter((10.0, 12.0))
    monkeypatch.setattr("scripts.generate_batch_data.time.perf_counter", lambda: next(times))
    pool = OpponentPool({"balanced": 1})

    def game_summary():
        records = list(iter_game_records(1, 20261208, opponent_pool=pool))
        terminal = records[-1]["game_metadata"]["terminal"]
        return terminal["result"]["scores_dict"], terminal["decision_count"]

    first_replay = game_summary()
    performance = measure_simulation_performance(
        1,
        20261208,
        opponent_pool=pool,
    )
    second_replay = game_summary()

    assert first_replay == second_replay
    assert len(first_replay[0]) == 4
    assert performance.games == 1
    assert performance.simulation_steps == performance.effective_decisions
    assert performance.simulation_steps == first_replay[1]
    assert performance.steps_per_second == first_replay[1] / 2
    assert performance.decisions_per_hour == first_replay[1] * 1800


def test_benchmark_cli_prints_performance_metrics(capsys, monkeypatch):
    monkeypatch.setattr(
        "scripts.generate_batch_data.measure_simulation_performance",
        lambda num_games, base_seed, opponent_pool=None: SimpleNamespace(
            games=num_games,
            simulation_steps=100,
            effective_decisions=100,
            steps_per_second=50.0,
            decisions_per_hour=180000.0,
        ),
    )

    assert main(["--benchmark", "--num-games", "1", "--base-seed", "7"]) == 0
    output = capsys.readouterr().out
    assert "每秒模擬步數：50.00 步/秒" in output
    assert "每小時可產出的有效決策筆數：180000.00 筆/小時" in output


def test_multiprocess_generation_matches_single_process_records(tmp_path):
    pool = OpponentPool({"balanced": 1})
    single_files = generate_batch_data(
        4,
        2,
        31000,
        tmp_path / "single",
        opponent_pool=pool,
    )
    parallel_files = generate_batch_data(
        4,
        2,
        31000,
        tmp_path / "parallel",
        opponent_pool=pool,
        workers=2,
    )

    def load_records(files):
        return [
            json.loads(line)
            for path in sorted(files)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    single_records = load_records(single_files)
    parallel_records = load_records(parallel_files)

    assert single_records == parallel_records
    assert {path.parent.name for path in parallel_files} == {
        "worker_001",
        "worker_002",
    }
    assert {
        record["base_seed"]
        for record in parallel_records
        if record["decision_id"] == "0"
    } == {31000, 31001, 31002, 31003}


def test_integrity_checker_reports_duplicate_seed_first(tmp_path):
    files = generate_batch_data(2, 1, 32000, tmp_path)
    second_file = files[1]
    rows = [
        json.loads(line)
        for line in second_file.read_text(encoding="utf-8").splitlines()
    ]
    for row in rows:
        row["base_seed"] = 32000
    second_file.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(BatchIntegrityError, match="種子 32000 重複"):
        validate_batch_integrity(files, (32000, 32001))
