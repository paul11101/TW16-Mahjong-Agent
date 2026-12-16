import json

from scripts.generate_batch_data import generate_batch_data
from scripts.validate_dataset import (
    build_handoff_report,
    main,
    validate_dataset,
)


def test_handoff_merges_only_normal_files_and_estimates_remaining_time(tmp_path):
    output_dir = tmp_path / "recent-batch"
    files = generate_batch_data(2, 1, 9600, output_dir)
    bad_rows = [
        json.loads(line)
        for line in files[1].read_text(encoding="utf-8").splitlines()
    ]
    bad_rows[0]["action"]["id"] = "not-a-legal-action"
    files[1].write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in bad_rows),
        encoding="utf-8",
    )
    latest_manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    rate = latest_manifest["production"]["measured_effective_decisions_per_hour"]
    expected = validate_dataset(files[0], target_decisions=1)
    target = expected.effective_decisions + 100

    handoff = build_handoff_report(
        files,
        target_decisions=target,
        measured_decisions_per_hour=rate,
        speed_source=str(output_dir / "manifest.json"),
    )

    assert handoff["readable_file_count"] == 1
    assert handoff["isolated_file_count"] == 1
    assert handoff["readable_normal_files"][0]["path"] == str(files[0])
    assert handoff["isolated_bad_files"][0]["path"] == str(files[1])
    assert handoff["complete_games"] == expected.complete_games
    assert handoff["unique_seed_count"] == 1
    assert handoff["effective_decisions"] == expected.effective_decisions
    assert handoff["remaining_decisions"] == 100
    assert handoff["estimated_remaining_hours"] == 100 / rate


def test_cli_writes_handoff_report_using_latest_manifest_speed(tmp_path):
    output_dir = tmp_path / "batch"
    generate_batch_data(1, 1, 9601, output_dir)
    manifest_path = output_dir / "manifest.json"
    output_report = tmp_path / "handoff.json"

    result = main([
        str(output_dir),
        "--target-decisions",
        "1",
        "--latest-batch-manifest",
        str(manifest_path),
        "--handoff-report",
        str(output_report),
        "--handoff-target-decisions",
        "10000000",
    ])

    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert result == 0
    assert report["target_decisions"] == 10_000_000
    assert report["readable_file_count"] == 1
    assert report["measured_effective_decisions_per_hour"] > 0
    assert report["speed_source"] == str(manifest_path.resolve())
    assert report["estimated_remaining_hours"] is not None


def test_handoff_quarantines_all_files_with_cross_file_duplicate_seed(tmp_path):
    output_dir = tmp_path / "batch"
    shard = generate_batch_data(1, 1, 9602, output_dir)[0]
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(shard.read_text(encoding="utf-8"), encoding="utf-8")

    handoff = build_handoff_report(
        (shard, duplicate),
        target_decisions=1_000_000,
    )

    assert handoff["readable_file_count"] == 0
    assert handoff["isolated_file_count"] == 2
    assert handoff["unique_seed_count"] == 0
    assert all(
        any("跨檔 seed 重複" in reason for reason in item["reasons"])
        for item in handoff["isolated_bad_files"]
    )
