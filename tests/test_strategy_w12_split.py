import json
from hashlib import sha256

import pytest

from src.rules.rule import RULESET_VERSION
from src.strategy.action_mask import ACTION_SPACE_SIZE
from src.strategy.convert_batch import W11_TEACHER
from src.strategy.dataset_split import build_w12_split
from src.strategy.feature_spec import FEATURE_SIZE
from src.strategy.training_sample import TrainingSample


def row(seed, step=0, game=None):
    return TrainingSample(
        game_id=game or f"g{seed}", decision_id=str(step),
        strategy_version=W11_TEACHER, rule_version=RULESET_VERSION,
        features=(0.0,) * FEATURE_SIZE, action_mask=(1,) * ACTION_SPACE_SIZE,
        action_index=0, wall_seed=seed,
    ).to_dict()


def shard(path, rows):
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return {"file": str(path), "sha256": sha256(data).hexdigest()}


def split(folder, shards):
    path = folder / "manifest.json"
    path.write_text(json.dumps({
        "shards": shards, "val_seeds": [10], "test_seeds": [11],
    }), encoding="utf-8")
    return build_w12_split(path, targets=(2, 5))


def test_scale_groups_share_holdout_and_keep_whole_walls(tmp_path):
    first = shard(tmp_path / "first.jsonl", [row(10), row(11), row(12), row(12, 1)])
    before = split(tmp_path, [first])
    assert before["train"]["5"]["missing"] == 3

    # 同牌山的不同局即使分在兩個檔案，也要一起選入。
    extra = shard(tmp_path / "next.jsonl", [row(12, game="other"), row(13), row(14)])
    after = split(tmp_path, [first, extra])

    assert after["val"] == before["val"] == {"wall_seeds": [10], "records": 1}
    assert after["test"] == before["test"] == {"wall_seeds": [11], "records": 1}
    # 目標是兩筆，仍要收齊牌山 12 的三筆決策。
    assert after["train"]["2"] == {
        "wall_seeds": [12], "records": 3, "missing": 0, "ready": True,
    }
    assert after["train"]["5"]["wall_seeds"] == [12, 13, 14]
    assert after["train"]["5"]["records"] == 5


@pytest.mark.parametrize("fault, message", [
    ("teacher", "教師"), ("duplicate", "重複決策"), ("holdout", "保留牌山"),
    ("game", "同一局"), ("hash", "SHA-256"),
])
def test_rejects_incompatible_shard(tmp_path, fault, message):
    base = shard(tmp_path / "base.jsonl", [row(10), row(11), row(12)])
    bad = row(13)
    if fault == "teacher":
        bad["strategy_version"] = "old_teacher"
    elif fault == "duplicate":
        bad = row(12)
    elif fault == "holdout":
        bad = row(10, 1)
    elif fault == "game":
        bad["game_id"] = "g12"

    extra = shard(tmp_path / "extra.jsonl", [bad])
    if fault == "hash":
        extra["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=message):
        split(tmp_path, [base, extra])