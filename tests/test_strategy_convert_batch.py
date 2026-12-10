import json
from pathlib import Path

import pytest

from src.strategy.convert_batch import convert_batch, main
from src.strategy.training_sample import TrainingSample

RAW = Path(__file__).resolve().parents[1] / "data/batch_w11/worker_001/vlog_bc_batch_000001.jsonl"


def first_rows():
    with RAW.open(encoding="utf-8") as stream:
        return [json.loads(next(stream)) for _ in range(2)]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_real_shards_keep_action_labels(tmp_path):
    discard, passed = first_rows()
    source = tmp_path / "raw"

    # 不同 worker 可以有同名分檔。
    for worker, row in enumerate((discard, passed)):
        write_rows(source / str(worker) / RAW.name, [row])

    output = tmp_path / "samples.jsonl"
    assert convert_batch(source, output) == 2

    samples = [
        TrainingSample.from_dict(json.loads(line))
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    # 原始牌譜的前兩筆是打出牌 3 和過牌。
    assert [s.action_index for s in samples] == [3, 124]

    for row, sample in zip((discard, passed), samples):
        assert (sample.game_id, sample.decision_id) == (row["game_id"], row["decision_id"])
        assert sample.wall_seed == row["base_seed"]
        assert len(sample.features) == 555
        assert len(sample.action_mask) == 125
        assert sample.action_mask[sample.action_index] == 1


@pytest.mark.parametrize("fault", ["teacher", "action", "duplicate"])
def test_invalid_step_reports_source_and_removes_partial_output(tmp_path, fault):
    first, bad = first_rows()
    if fault == "teacher":
        bad["strategy_version"] = "other_teacher"
    elif fault == "action":
        # 保留原 ID，只改動作內容，也必須拒絕。
        bad["action"]["tile"] = 8
    else:
        bad = first

    source, output = tmp_path / "raw.jsonl", tmp_path / "samples.jsonl"
    # 先放一筆有效資料，確認第二筆出錯時會清除已寫入的樣本。
    write_rows(source, [first, bad])

    with pytest.raises(ValueError) as exc:
        convert_batch(source, output)

    message = str(exc.value)
    assert f"{source}:2" in message
    assert f"步號={bad['decision_id']}" in message
    assert not output.exists()


@pytest.mark.parametrize("field", ["action", "legal_actions"])
@pytest.mark.parametrize("key, value", [("tile", True), ("tiles", [False])])
def test_rejects_boolean_tiles(tmp_path, field, key, value):
    # 實選動作與合法清單都要檢查，包含單張牌與牌組。
    row, _ = first_rows()
    action = row["action"] if field == "action" else row["legal_actions"][0]
    action[key] = value

    source = tmp_path / "raw.jsonl"
    write_rows(source, [row])
    with pytest.raises(ValueError, match="有效牌號"):
        convert_batch(source, tmp_path / "out.jsonl")


@pytest.mark.parametrize("seed", [None, True, -1, "42", 1.0])
def test_rejects_invalid_seed(tmp_path, seed):
    row, _ = first_rows()
    row["base_seed"] = seed

    source = tmp_path / "raw.jsonl"
    write_rows(source, [row])
    with pytest.raises(ValueError, match="base_seed"):
        convert_batch(source, tmp_path / "out.jsonl")


@pytest.mark.parametrize("args", [[], ["test_teacher"], ["--teacher", "test_teacher"]])
def test_cli_teacher(tmp_path, monkeypatch, args):
    # 涵蓋 PyCharm 直接執行，以及兩種手動指定教師的方式。
    row, _ = first_rows()
    if args:
        row["strategy_version"] = "test_teacher"
    row["base_seed"] = 0

    source, output = tmp_path / "raw.jsonl", tmp_path / "out.jsonl"
    write_rows(source, [row])
    monkeypatch.setattr(
        "sys.argv",
        ["convert_batch", "--source", str(source), "--output", str(output), *args],
    )
    main()

    sample = TrainingSample.from_dict(json.loads(output.read_text(encoding="utf-8")))
    assert (sample.strategy_version, sample.wall_seed) == (row["strategy_version"], 0)