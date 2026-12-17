import json
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.strategy.convert_batch import W11_TEACHER, convert_batch
from src.strategy.dataset_builder import write_dataset
from src.strategy.dataset_loader import DecisionDataset, audit_w13
from src.strategy.generate_dataset import generate_records


# 用專案的資料產生器建立三筆決策，讓測試讀取實際的 JSONL 格式
@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("decisions") / "decisions.jsonl"
    write_dataset(generate_records(limit=3), path)
    return path


def test_batches_match_jsonl(source):
    expected = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    dataset = DecisionDataset(source)
    assert len(dataset) == 3

    # 刻意改變取樣順序，最後一批只剩一筆。
    loader = DataLoader(dataset, batch_size=2, sampler=[2, 0, 1])
    first, last = loader
    assert first["features"].shape == (2, 555)
    assert first["features"].dtype == torch.float32
    assert first["action_mask"].shape == (2, 125)
    assert first["action_mask"].dtype == torch.bool
    assert first["action_index"].shape == (2,)
    assert first["action_index"].dtype == torch.long
    assert last["features"].shape == (1, 555)

    # 按取樣順序對回原始資料，確認牌面、遮罩與教師答案來自同一筆決策
    for batch, indices in ((first, [2, 0]), (last, [1])):
        for pos, index in enumerate(indices):
            row = expected[index]
            assert batch["game_id"][pos] == row["game_id"]
            assert batch["decision_id"][pos] == row["decision_id"]
            assert torch.equal(batch["features"][pos], torch.tensor(row["features"], dtype=torch.float32))
            assert batch["action_mask"][pos].tolist() == [bool(x) for x in row["action_mask"]]
            assert batch["action_index"][pos].item() == row["action_index"]


def test_rejects_illegal_label(source, tmp_path):
    lines = source.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    # 把第二筆的教師答案改成非法動作，確認錯誤訊息指出第 2 行
    row["action_index"] = row["action_mask"].index(0)
    path = tmp_path / "bad.jsonl"
    path.write_text(lines[0] + "\n" + json.dumps(row), encoding="utf-8")

    with pytest.raises(ValueError, match="line 2: .*legal action"):
        DecisionDataset(path)[1]


# 空檔案應在建立資料集時就被拒絕
def test_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.touch()
    with pytest.raises(ValueError, match="empty"):
        DecisionDataset(path)


# 取兩局保留牌山與一局訓練牌山，另留等長的一局測試替換。
@pytest.fixture
def inventory(tmp_path):
    source = Path(__file__).resolve().parents[1] / "data/batch_w11/worker_001/vlog_bc_batch_000001.jsonl"
    games = {}
    for line in source.read_bytes().splitlines(keepends=True):
        games.setdefault(json.loads(line)["base_seed"], []).append(line)

    batch = tmp_path / "data/batch_w11" / source.name
    batch.parent.mkdir(parents=True)
    batch.write_bytes(b"".join(games[41000] + games[41005] + games[41006]))
    samples = tmp_path / "w11.jsonl"
    convert_batch(batch, samples)
    config = {
        "val_seeds": [41000], "test_seeds": [41005],
        "shards": [{"file": samples.name, "sha256": sha256(samples.read_bytes()).hexdigest()}],
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/w12_shards.json").write_text(json.dumps(config), encoding="utf-8")
    folder = tmp_path / "data/raw_million_shards"
    folder.mkdir()
    summary = {"teacher": {"version": W11_TEACHER}, "delivery_ready": True,
               "sha256_verified_shards": 0, "shards": []}
    (folder / "validation_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return batch, games


def test_inventory_rejects_replaced_game_with_same_size(tmp_path, inventory):
    batch, games = inventory
    result = audit_w13(tmp_path)
    assert result["splits"]["train"]["records"] == len(games[41006])
    assert result["missing"] == 10_000_000 - len(games[41006])
    assert len(games[41006]) == len(games[41007])
    batch.write_bytes(b"".join(games[41000] + games[41005] + games[41007]))
    with pytest.raises(ValueError, match="W11"):
        audit_w13(tmp_path)


@pytest.mark.parametrize("key, bad, message", [
    ("data_gen_version", "other", "生成版本"), ("bot_style", "aggressive", "教師風格"),
])
def test_conversion_and_inventory_reject_same_source(tmp_path, inventory, key, bad, message):
    batch, _ = inventory
    first, rest = batch.read_bytes().split(b"\n", 1)
    row = json.loads(first)
    row[key] = bad
    batch.write_bytes(json.dumps(row).encode() + b"\n" + rest)
    with pytest.raises(ValueError, match=message):
        audit_w13(tmp_path)
    with pytest.raises(ValueError, match=message):
        convert_batch(batch, tmp_path / "bad.jsonl")


def test_inventory_checks_completeness_per_file(tmp_path, inventory):
    batch, _ = inventory
    first, rest = batch.read_bytes().split(b"\n", 1)
    batch.write_bytes(first + b"\n")
    batch.with_name("vlog_bc_batch_000002.jsonl").write_bytes(rest)
    with pytest.raises(ValueError, match="非完整牌局"):
        audit_w13(tmp_path)
