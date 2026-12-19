import json
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts.generate_batch_data import generate_batch_data
from scripts.validate_dataset import (
    export_standard_sample_package,
    main,
    build_w13_shard_lists,
    top_up_dataset,
    validate_dataset,
)
from src.rules.opponent_pool import OpponentPool


@pytest.fixture(scope="module")
def exported_game(tmp_path_factory):
    folder = tmp_path_factory.mktemp("vlog-export")
    output = generate_batch_data(
        1,
        1,
        73,
        folder,
        opponent_pool=OpponentPool({"balanced": 1}),
    )[0]
    return output.read_bytes().splitlines()


def _write_mutated_dataset(tmp_path, exported_game, change):
    records = [json.loads(line) for line in exported_game]
    change(records)
    path = tmp_path / "mutated.jsonl"
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def test_generated_game_passes_export_consistency_validation(exported_game):
    assert exported_game
    records = [json.loads(line) for line in exported_game]
    terminal = records[-1]["game_metadata"]["terminal"]
    assert terminal["completed"] is True
    assert (
        terminal["decision_count"]
        == len(records)
    )


def test_validator_accepts_complete_generated_export(exported_game, tmp_path):
    dataset = tmp_path / "complete.jsonl"
    dataset.write_bytes(b"\n".join(exported_game) + b"\n")

    report = validate_dataset(dataset)

    assert report.valid
    assert report.records == len(exported_game)
    assert report.games == 1
    assert report.complete_games == 1
    assert report.effective_decisions == len(exported_game)
    assert report.complete_game_seeds == (73,)


def test_cross_file_census_excludes_duplicate_games_and_reserved_seeds(
    tmp_path,
):
    first = generate_batch_data(
        1, 1, 811, tmp_path / "first", opponent_pool=OpponentPool({"balanced": 1}),
    )[0]
    second = generate_batch_data(
        1, 1, 812, tmp_path / "second", opponent_pool=OpponentPool({"balanced": 1}),
    )[0]
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_bytes(first.read_bytes())

    report = validate_dataset(
        (first, duplicate, second),
        target_decisions=1,
        reserved_seeds=(812,),
    )

    first_game = [
        json.loads(line)
        for line in first.read_text(encoding="utf-8").splitlines()
    ]
    assert report.complete_games == 0
    assert report.effective_decisions == 0
    assert set(report.observed_seeds) == {811, 812}
    assert report.reserved_seed_overlaps == (812,)
    assert report.duplicate_decisions == len(first_game)
    assert any("duplicated across dataset files" in issue.message for issue in report.issues)
    assert any("reserved validation seed" in issue.message for issue in report.issues)


def test_w13_partition_quarantines_whole_shard_on_any_reserved_seed(
    exported_game, tmp_path,
):
    second_game = generate_batch_data(
        1, 1, 812, tmp_path / "second", opponent_pool=OpponentPool({"balanced": 1}),
    )[0]
    shard_bytes = b"\n".join(exported_game) + b"\n" + second_game.read_bytes()
    shard = tmp_path / "vlog_bc_batch_000001.jsonl"
    shard.write_bytes(shard_bytes)
    record_count = len(exported_game) + len(second_game.read_bytes().splitlines())
    digest = sha256(shard_bytes).hexdigest()
    metadata = {
        "file": shard.name,
        "sha256": digest,
        "complete_games": 2,
        "effective_decisions": record_count,
    }
    metadata_path = tmp_path / "vlog_bc_batch_000001.meta.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    shard_entry = {
        **metadata,
        "metadata_file": metadata_path.name,
    }
    manifest = {
        "teacher": {"version": "baseline_style_wrapper_v1"},
        "complete_games": 2,
        "effective_decisions": record_count,
        "shards": [shard_entry],
    }
    completion = {
        "delivery_ready": True,
        "validation_errors": 0,
        "reserved_seed_overlaps": [],
        "teacher": {"version": "baseline_style_wrapper_v1"},
        "complete_games": 2,
        "effective_decisions": record_count,
        "sha256_verified_shards": 1,
        "shards": [metadata],
    }
    manifest_path = tmp_path / "manifest.json"
    completion_path = tmp_path / "validation_summary.json"
    reserved_path = tmp_path / "w12_shards.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    reserved_path.write_text(
        json.dumps({"val_seeds": [73], "test_seeds": [90]}),
        encoding="utf-8",
    )

    available, quarantined = build_w13_shard_lists(
        manifest_path, completion_path, reserved_path,
    )

    assert available["shards"] == []
    assert available["effective_decisions"] == 0
    assert quarantined["shard_count"] == 1
    assert quarantined["effective_decisions"] == record_count
    assert any(
        "reserved validation/test seeds overlap: [73]" in reason
        for reason in quarantined["shards"][0]["reasons"]
    )


def test_census_counts_only_the_agreed_teacher_version(tmp_path):
    dataset = generate_batch_data(
        1, 1, 813, tmp_path, opponent_pool=OpponentPool({"balanced": 1}),
    )[0]

    report = validate_dataset(
        dataset,
        target_decisions=1,
        teacher_version="some-other-teacher",
    )

    assert report.complete_games == 0
    assert report.effective_decisions == 0
    assert any("does not match required teacher_version" in issue.message for issue in report.issues)


def test_top_up_adds_only_complete_games_until_target_is_met(tmp_path):
    source = generate_batch_data(
        1, 1, 814, tmp_path / "source", opponent_pool=OpponentPool({"balanced": 1}),
    )[0]
    source_report = validate_dataset(source)
    target = source_report.effective_decisions + 1

    generated, report = top_up_dataset(
        (source,),
        tmp_path / "top-up",
        target_decisions=target,
        opponent_weights={"balanced": 1},
    )

    assert generated
    assert report.effective_decisions >= target
    assert report.complete_games > source_report.complete_games
    assert all(path.parent.parent.name == "top-up" for path in generated)


def test_validator_rejects_chosen_action_outside_legal_actions(
    exported_game,
    tmp_path,
):
    path = _write_mutated_dataset(
        tmp_path,
        exported_game,
        lambda rows: rows[0]["action"].update(id="not_legal"),
    )

    report = validate_dataset(path)

    assert not report.valid
    assert any("not exactly present in legal_actions" in item.message for item in report.issues)


def test_validator_rejects_mismatched_ruleset_version(exported_game, tmp_path):
    path = _write_mutated_dataset(
        tmp_path,
        exported_game,
        lambda rows: rows[0].update(ruleset_version="0.9.0"),
    )

    report = validate_dataset(path)

    assert not report.valid
    assert any(item.category == "ruleset" for item in report.issues)


def test_validator_rejects_mismatched_data_generation_version(
    exported_game,
    tmp_path,
):
    path = _write_mutated_dataset(
        tmp_path,
        exported_game,
        lambda rows: rows[0].update(data_gen_version="2.0.0"),
    )

    report = validate_dataset(path)

    assert not report.valid
    assert any(item.category == "data_generation" for item in report.issues)


def test_validator_rejects_hidden_observation_fields(exported_game, tmp_path):
    path = _write_mutated_dataset(
        tmp_path,
        exported_game,
        lambda rows: rows[0]["observation"].update(wall=[1, 2, 3]),
    )

    report = validate_dataset(path)

    assert not report.valid
    assert any("unexpected fields" in item.message for item in report.issues)
    assert any("牌牆" in item.recommendation for item in report.issues)


def test_validator_rejects_missing_or_incomplete_game_summary(
    exported_game,
    tmp_path,
):
    def remove_terminal(rows):
        del rows[-1]["game_metadata"]["terminal"]

    path = _write_mutated_dataset(tmp_path, exported_game, remove_terminal)
    report = validate_dataset(path)

    assert not report.valid
    assert any("missing its terminal summary" in item.message for item in report.issues)
    assert report.complete_games == 0
    assert report.effective_decisions == 0


def test_validator_rejects_decision_sequence_gaps(exported_game, tmp_path):
    path = _write_mutated_dataset(
        tmp_path,
        exported_game,
        lambda rows: rows[1].update(decision_id="17"),
    )

    report = validate_dataset(path)

    assert not report.valid
    assert any("expected decision_id" in item.message for item in report.issues)


def test_validator_rejects_corrupted_settlement(exported_game, tmp_path):
    def corrupt_score(rows):
        rows[-1]["game_metadata"]["terminal"]["result"]["scores_dict"]["0"] += 1

    path = _write_mutated_dataset(tmp_path, exported_game, corrupt_score)
    report = validate_dataset(path)

    assert not report.valid
    assert any("scores_dict and score_delta" in item.message for item in report.issues)
    assert report.complete_games == 0
    assert report.effective_decisions == 0


def test_sample_package_contains_original_records_and_production_manifest(
    exported_game,
    tmp_path,
    capsys,
):
    dataset = tmp_path / "source.jsonl"
    original_bytes = b"\n".join(exported_game) + b"\n"
    dataset.write_bytes(original_bytes)
    package = tmp_path / "samples" / "standard.zip"
    measured_speed = 5000.0
    report = validate_dataset(
        dataset,
        measured_decisions_per_hour=measured_speed,
    )

    written = export_standard_sample_package(dataset, package, report, sample_games=1)

    assert written == package
    with ZipFile(package) as archive:
        assert set(archive.namelist()) == {"samples.jsonl", "manifest.json"}
        assert archive.read("samples.jsonl") == original_bytes
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["teacher"]["strategy_versions"] == [
        json.loads(exported_game[0])["strategy_version"]
    ]
    assert manifest["teacher"]["data_generation_versions"] == [
        json.loads(exported_game[0])["data_gen_version"]
    ]
    assert manifest["teacher"]["ruleset_versions"] == [
        json.loads(exported_game[0])["ruleset_version"]
    ]
    assert manifest["seed_segment"] == {
        "start": 73,
        "end": 73,
        "seeds": [73],
    }
    assert manifest["production"]["measured_effective_decisions_per_hour"] == measured_speed
    assert manifest["production"]["estimated_remaining_hours"] == (
        1_000_000 - len(exported_game)
    ) / measured_speed

    assert main([
        str(dataset),
        "--measured-decisions-per-hour",
        "5,000.00",
    ]) == 0
    output = capsys.readouterr().out
    assert f"有效決策筆數（(game_id, decision_id) 去重）：{len(exported_game):,} 筆" in output
    assert "實測有效產速：5,000.00 筆/小時" in output
    assert "預估補足至目標所需時間：" in output


def test_validator_tracks_multiple_win_actions_without_mutating_metadata(
    exported_game,
    tmp_path,
):
    def create_multiple_winners(rows):
        chosen = {}
        for row in rows:
            seat = row["observation"]["seat"]
            chosen.setdefault(seat, row)
        assert len(chosen) == 4

        for row in rows:
            if row["action"]["action"] == "win":
                row["action"] = next(
                    action
                    for action in row["legal_actions"]
                    if action["action"] != "win"
                )

        winners = list(chosen)[:2]
        for seat in winners:
            row = chosen[seat]
            win_action = {
                "id": f"validation-win-{seat}",
                "action": "win",
                "tile": None,
                "tiles": [],
                "kong_type": None,
            }
            row["legal_actions"].append(win_action)
            row["action"] = win_action

        result = rows[-1]["game_metadata"]["terminal"]["result"]
        result["win_type"] = "self_draw"
        result["winner_seats"] = winners
        result["loser_seat"] = None
        result["total_fans"] = None
        result["fan_details"] = []
        result["winner_fan_results"] = {
            str(seat): {
                "seat": seat,
                "total_fans": 0,
                "fan_details": [],
            }
            for seat in winners
        }

    path = _write_mutated_dataset(tmp_path, exported_game, create_multiple_winners)
    report = validate_dataset(path)

    assert report.valid, report.issues
