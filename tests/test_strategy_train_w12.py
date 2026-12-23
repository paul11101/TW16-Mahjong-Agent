import json
from hashlib import sha256

import pytest
import torch

from src.rules.rule import RULESET_VERSION
from src.strategy import train_vlog_bc as trainer
from src.strategy.action_mask import ACTION_SPACE_SIZE
from src.strategy.convert_batch import W11_TEACHER
from src.strategy.dataset_split import BC_CONFIG, TrainingSplit, _PackedSamples, load_w12_split
from src.strategy.feature_spec import FEATURE_SIZE
from src.strategy.training_sample import TrainingSample


def write_shard(path, decisions):
    # 每筆提供兩個合法動作，確保模型能實際計算訓練損失
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for seed, step in decisions:
            sample = TrainingSample(
                game_id=f"g{seed}",
                decision_id=str(step),
                wall_seed=seed,
                strategy_version=W11_TEACHER,
                rule_version=RULESET_VERSION,
                features=(float(step % 4),) + (0.0,) * (FEATURE_SIZE - 1),
                action_mask=(1, 1) + (0,) * (ACTION_SPACE_SIZE - 2),
                action_index=step % 2,
            )
            stream.write(json.dumps(sample.to_dict()) + "\n")

    return {
        "file": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


@pytest.fixture
def manifest(tmp_path):
    first = [(10, 0), (11, 0)] + [(12, i) for i in range(130)]
    second = [(13, i) for i in range(130)]

    config = {
        "shards": [
            write_shard(tmp_path / "a.jsonl", first),
            write_shard(tmp_path / "b.jsonl", second),
        ],
        "val_seeds": [10],
        "test_seeds": [11],
    }

    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


# 驗證跨分檔取樣順序及保留牌山
def test_shards_preserve_batch_order_and_holdout(manifest):
    split = load_w12_split(manifest, "trial")

    assert len(split.train) == 260
    assert len(split.val) == 1
    assert split.val[0]["game_id"] == "g10"

    rows = split.train.__getitems__([130, 2, 259, 0])

    assert [(r["game_id"], r["decision_id"]) for r in rows] == [
        ("g13", "0"),
        ("g12", "2"),
        ("g13", "129"),
        ("g12", "0"),
    ]
    assert split.source["wall_seeds"]["test"] == [11]


# 資料量不足時禁止啟動正式實驗
@pytest.mark.parametrize("group", ["100k", "1m"])
def test_small_dataset_cannot_start_formal_run(manifest, group):
    with pytest.raises(ValueError, match="還差"):
        load_w12_split(manifest, group)


def test_resume_matches_continuous_training(manifest, tmp_path, monkeypatch):
    # 有 CUDA 時直接使用 GPU 驗證
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            trainer, "training_device", lambda _: torch.device("cpu")
        )

    batches = []
    original = trainer.run_epoch

    # 記錄實際進入模型的批次順序
    def trace(model, loader, optimizer=None, *, device):
        def records():
            for batch in loader:
                if optimizer is not None:
                    batches.append(list(zip(
                        batch["game_id"], batch["decision_id"]
                    )))
                yield batch

        return original(model, records(), optimizer, device=device)

    monkeypatch.setattr(trainer, "run_epoch", trace)

    # 連續訓練兩輪
    full = trainer.train_w12(manifest, tmp_path, epochs=2)
    expected_batches = batches.copy()
    batches.clear()

    # 完成第一輪後重新載入權重，接續第二輪
    first = trainer.train_w12(manifest, tmp_path, epochs=1)
    resumed = trainer.train_w12(
        manifest, tmp_path, epochs=2, resume=first
    )

    assert batches == expected_batches
    assert [len(b) for b in batches] == [128, 128, 4] * 2

    a = torch.load(full, map_location="cpu", weights_only=True)
    b = torch.load(resumed, map_location="cpu", weights_only=True)

    assert a["updates"] == b["updates"] == 6
    assert a["samples"] == b["samples"] == 520
    assert a["source"] == b["source"]

    # 模型、最佳化器及亂數狀態必須完全一致
    for key in (
        "model_state_dict",
        "optimizer_state_dict",
        "shuffle_rng",
        "torch_rng",
        "cuda_rng",
    ):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    assert a["history"][-1]["val"] == b["history"][-1]["val"]

    # 修改資料切分後，原本的存檔必須拒絕續訓
    config = json.loads(manifest.read_text(encoding="utf-8"))
    config["val_seeds"], config["test_seeds"] = [11], [10]
    manifest.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="續訓資料不符"):
        trainer.train_w12(manifest, tmp_path, epochs=2, resume=first)


def test_fixed_updates_resume_with_partial_batch(manifest, tmp_path, monkeypatch):
    # 模擬正式組跨輪接續不足一批的資料
    split = load_w12_split(manifest, "trial")
    split.source["group"] = "100k"
    split.config["updates"] = 5

    if not torch.cuda.is_available():
        split.config["device"] = "cpu"

    monkeypatch.setattr(
        trainer, "load_w12_split", lambda path, group: split
    )

    save = trainer._save_checkpoint
    first = tmp_path / "first.pt"

    def keep_first(path, state):
        save(path, state)
        if state["epoch"] == 1:
            assert len(state["carry"]) == 4
            save(first, state)

    monkeypatch.setattr(trainer, "_save_checkpoint", keep_first)

    full = trainer.train_w12(manifest, tmp_path, group="100k")
    resumed = trainer.train_w12(
        manifest, tmp_path, group="100k", resume=first
    )

    a = torch.load(full, map_location="cpu", weights_only=True)
    b = torch.load(resumed, map_location="cpu", weights_only=True)

    assert a["samples"] == b["samples"] == 5 * 128
    assert [item["updates"] for item in b["history"]] == [2, 2, 1]

    # 逐輪比對取樣順序的雜湊，尾批接錯位置也能驗出
    assert [item["order_sha256"] for item in a["history"]] == [
        item["order_sha256"] for item in b["history"]
    ]

    torch.testing.assert_close(
        a["model_state_dict"], b["model_state_dict"], rtol=0, atol=0
    )


def test_w13_packed_batches_resume_with_tail(tmp_path, monkeypatch):
    # 用兩次更新作為一段，讓最後一段只剩不足一批的資料。
    config = dict(BC_CONFIG, updates=2)
    size = config["batch_size"]
    count = 4 * size + 5
    path = tmp_path / "packed.jsonl"
    write_shard(path, [(10, 0)] + [(12, i) for i in range(count)])
    train, val = _PackedSamples(), _PackedSamples()
    for line in path.read_bytes().splitlines():
        sample = TrainingSample.from_dict(json.loads(line))
        (val if sample.wall_seed == 10 else train).append(sample)

    split = TrainingSplit(train, val, {"group": "10m"}, config)
    monkeypatch.setattr(trainer, "load_w13_split", lambda _: split)
    if not torch.cuda.is_available():
        monkeypatch.setattr(trainer, "training_device", lambda _: torch.device("cpu"))

    full = trainer.train_w12(path, tmp_path, group="10m")
    # 從第一段存檔續訓，與連續訓練的各段驗證結果及最終權重比對。
    first = full.with_name("step_2.pt")
    resumed = trainer.train_w12(path, tmp_path, group="10m", resume=first)
    a = torch.load(full, map_location="cpu", weights_only=True)
    b = torch.load(resumed, map_location="cpu", weights_only=True)

    # 各段應依序消耗同一次洗牌的結果，續訓也不能漏讀或重讀。
    order = torch.randperm(count, generator=torch.Generator().manual_seed(config["seed"]))
    expected = [sha256(chunk.numpy().tobytes()).hexdigest() for chunk in order.split(2 * size)]
    for saved in (a, b):
        assert saved["samples"] == count and saved["updates"] == 5
        assert [h["updates"] for h in saved["history"]] == [2, 2, 1]
        assert [h["order_sha256"] for h in saved["history"]] == expected

    assert [h["val"] for h in a["history"]] == [h["val"] for h in b["history"]]
    torch.testing.assert_close(a["model_state_dict"], b["model_state_dict"], rtol=0, atol=0)
