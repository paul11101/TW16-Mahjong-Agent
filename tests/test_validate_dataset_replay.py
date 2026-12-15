import json

from scripts.generate_batch_data import generate_batch_data
from scripts.validate_dataset import (
    main,
    validate_dataset,
    verify_sampled_replays,
)
from src.rules.opponent_pool import OpponentPool


def _generated_file(tmp_path, seed, opponent_pool=None):
    return generate_batch_data(
        1,
        1,
        seed,
        tmp_path,
        opponent_pool=opponent_pool or OpponentPool({"balanced": 1}),
    )[0]


def _read_rows(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_replay_verification_accepts_a_generated_game(tmp_path):
    dataset = _generated_file(tmp_path, 9301)

    report = verify_sampled_replays(
        (dataset,),
        sample_games=1,
        random_seed=42,
    )

    assert report.sampled_games == 1
    assert report.verified_games == 1
    assert report.issues == ()
    assert report.quarantined_files == ()


def test_first_action_mismatch_quarantines_shard_and_reports_step(
    tmp_path,
    capsys,
):
    dataset = _generated_file(tmp_path, 9302)
    rows = _read_rows(dataset)
    changed_step = next(
        index
        for index, row in enumerate(rows)
        if any(
            action != row["action"] and action["action"] != "win"
            for action in row["legal_actions"]
        )
    )
    rows[changed_step]["action"] = next(
        action
        for action in rows[changed_step]["legal_actions"]
        if action != rows[changed_step]["action"]
        and action["action"] != "win"
    )
    _write_rows(dataset, rows)

    report = validate_dataset(dataset, target_decisions=1)
    assert report.valid, report.issues
    replay = verify_sampled_replays(
        dataset,
        sample_games=1,
        random_seed=0,
    )

    assert replay.verified_games == 0
    assert replay.quarantined_files == (dataset,)
    assert replay.issues[0].step == changed_step
    assert replay.issues[0].category == "action"

    assert main([
        str(dataset),
        "--target-decisions",
        "1",
        "--replay-sample-games",
        "1",
    ]) == 1
    output = capsys.readouterr().out
    assert "[隔離檔]" in output
    assert f"步號 {changed_step}" in output
    assert dataset.name in output


def test_final_score_mismatch_is_reported_at_terminal_step(tmp_path):
    dataset = _generated_file(tmp_path, 7, OpponentPool())
    rows = _read_rows(dataset)
    scores = rows[-1]["game_metadata"]["terminal"]["result"]["scores_dict"]
    values = [scores[str(seat)] for seat in range(4)]
    for seat in range(4):
        scores[str(seat)] = values[(seat + 1) % 4]
        rows[-1]["game_metadata"]["terminal"]["result"]["score_delta"][
            str(seat)
        ] = scores[str(seat)] - 20_000
    _write_rows(dataset, rows)

    report = validate_dataset(dataset, target_decisions=1)
    assert report.valid, report.issues
    replay = verify_sampled_replays(
        dataset,
        sample_games=1,
        random_seed=0,
    )

    assert replay.verified_games == 0
    assert replay.issues[0].category == "scores"
    assert replay.issues[0].step == len(rows) - 1
    assert "終局四家分數" in replay.issues[0].message
