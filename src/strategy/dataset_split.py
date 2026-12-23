import json

from array import array
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.utils.data import Dataset, Subset

from .convert_batch import W11_TEACHER
from .dataset_loader import (TARGET, DecisionDataset, ShardDataset, reserved_splits, verified_lines,)
from .feature_spec import FEATURE_SIZE
from .generate_dataset import generate_records
from .ruleset_validation import validate_ruleset_version
from .training_sample import SCHEMA_VERSION, TrainingSample
from .validate_dataset import audit_batches

@dataclass(frozen=True)
class GameSplit:
    train: Subset
    val: Subset
    test: Subset
    excluded_game: str | None

def split_v1_by_game(dataset: DecisionDataset, seed: int = 42) -> GameSplit:
    groups = defaultdict(list)
    tail = None

    # 依局號收集每筆決策的列索引，讓同一局的決策一起分組
    with dataset.path.open("rb") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if type(row.get("wall_seed")) is not int:
                raise ValueError(f"line {index + 1}: missing W8 wall_seed")

            groups[row["game_id"]].append(index)
            # W8 逐局遞增牌山種子，最大種子對應可能被截斷的尾局
            if tail is None or row["wall_seed"] > tail["wall_seed"]:
                tail = row


    if tail is None:
        raise ValueError("empty dataset")

    game_id = tail["game_id"]
    count = len(groups[game_id])
    matched = 0
    # 從尾局種子重播並多取一筆，檢查檔案是否在這局結束前停止寫入
    for record in generate_records(limit=count + 1, start_seed=tail["wall_seed"]):
        if record.game_id != game_id:
            break

        if (record.strategy_version, record.rule_version) != (tail["strategy_version"], tail["rule_version"]):
            raise ValueError("tail replay version mismatch")

        matched += 1

    excluded = None
    if matched < count:
        raise ValueError("tail game does not match W8 replay")

    # 多出的決策仍屬於尾局，切分時排除這局並記下局號
    if matched > count:
        excluded = game_id
        del groups[game_id]

    games = sorted(groups)
    if len(games) < 3:
        raise ValueError("at least 3 complete games are required")

    # 用固定種子打亂局號，驗證集和測試集各取約一成，至少各一局
    Random(seed).shuffle(games)
    holdout = max(1, (len(games) + 5) // 10)

    # 用列索引共用原始資料集，組內保留 JSONL 的順序
    def subset(ids: list[str]) -> Subset:
        return Subset(dataset, sorted(i for game in ids for i in groups[game]))

    return GameSplit(
        train=subset(games[2 * holdout:]),
        val=subset(games[:holdout]),
        test=subset(games[holdout:2 * holdout]),
        excluded_game=excluded,
    )


ROOT = Path(__file__).resolve().parents[2]
W12_MANIFEST = ROOT / "configs/w12_shards.json"
# 各規模實驗共用相同的模型與訓練設定
BC_CONFIG = {
    "version": "bc_v2",
    "device": "cuda",
    "seed": 42,
    "optimizer": "Adam",
    "lr": 0.001,
    "batch_size": 128,
    "updates": 8000,
    "sampling": "shuffle_without_replacement_each_pass",
}


def build_w12_split(manifest: Path, targets=(100_000, 1_000_000)) -> dict:
    return _scan_w12(manifest, targets)


def _scan_w12(manifest: Path, targets, locations=None) -> dict:
    if not targets or any(type(n) is not int or n < 1 for n in targets):
        raise ValueError("訓練目標必須是正整數")

    config = json.loads(manifest.read_text(encoding="utf-8"))
    val, test = config["val_seeds"], config["test_seeds"]
    reserved = set(reserved_splits(config))

    counts = defaultdict(int)
    game_seeds, seen = {}, set()
    started = perf_counter()

    for index, shard in enumerate(config["shards"]):
        path = ROOT / shard["file"]
        line_no = 0
        offset = 0

        # 一次掃描同時驗證樣本、計算檔案雜湊及各牌山的決策數。
        with closing(verified_lines(path, shard["sha256"])) as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    sample = TrainingSample.from_dict(json.loads(line))
                    seed = sample.wall_seed
                    if seed is None or sample.strategy_version != W11_TEACHER:
                        raise ValueError("缺少牌山種子或教師版本不符")
                    validate_ruleset_version(sample.rule_version)

                    # 驗證與測試只取自第一份固定資料，後續分檔只能補訓練資料。
                    if index > 0 and seed in reserved:
                        raise ValueError("新增分檔使用了保留牌山")
                    if game_seeds.setdefault(sample.game_id, seed) != seed:
                        raise ValueError("同一局出現兩個牌山種子")

                    # 步號只在同一局內唯一，跨分檔也要連同局號一起核對。
                    key = (sample.game_id, sample.decision_id)
                    if key in seen:
                        raise ValueError(f"重複決策 {key}")
                    seen.add(key)
                    counts[seed] += 1
                    if locations is not None:
                        locations[seed].append((path, offset, line_no))
                        offset += len(line)

                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path.name}:{line_no} {error}") from error

        if line_no == 0:
            raise ValueError(f"{path.name} 是空分檔")

    elapsed = perf_counter() - started
    missing_seeds = reserved.difference(counts)
    if missing_seeds:
        raise ValueError(f"資料缺少保留牌山：{sorted(missing_seeds)}")

    # 兩組依相同順序取完整牌山，十萬組自然包含在百萬組裡。
    training = {}
    for target in targets:
        seeds, rows = [], 0
        for seed, count in counts.items():
            if seed in reserved:
                continue
            seeds.append(seed)
            rows += count
            if rows >= target:
                break

        training[str(target)] = {
            "wall_seeds": seeds,
            "records": rows,
            "missing": max(0, target - rows),
            "ready": rows >= target,
        }

    return {
        "teacher": W11_TEACHER,
        "shards": config["shards"],
        "training_config": BC_CONFIG.copy(),
        "games": len(game_seeds),
        "records": len(seen),
        "val": {"wall_seeds": val, "records": sum(counts[s] for s in val)},
        "test": {"wall_seeds": test, "records": sum(counts[s] for s in test)},
        "train": training,
        "scan_seconds": elapsed,
        "records_per_second": round(len(seen) / elapsed, 1),
    }


@dataclass(frozen=True)
class TrainingSplit:
    train: Dataset
    val: Dataset
    source: dict
    config: dict


def load_w12_split(manifest: Path, group: str) -> TrainingSplit:
    targets = {
        "trial": 100000,
        "100k": 100000,
        "1m": 1000000,
    }

    if group not in targets:
        raise ValueError(f"未知的 W12 組別:{group}")

    target = targets[group]
    locations = defaultdict(list)
    plan = _scan_w12(manifest, (target,), locations)
    selected = plan["train"][str(target)]

    if group != "trial" and not selected["ready"]:
        raise ValueError(f"{group} 訓練資料還差 {selected['missing']:,} 筆")

    if not selected["records"]:
        raise ValueError("沒有可用的訓練牌山")

    def dataset(part: dict) -> ShardDataset:
        return ShardDataset([row for seed in part["wall_seeds"] for row in locations[seed]])


    parts = {
        "train": selected,
        "val": plan["val"],
        "test": plan["test"],
    }

    source = {
        "group": group,
        "teacher": plan["teacher"],
        "schema_version": SCHEMA_VERSION,
        "shards": plan["shards"],
        "wall_seeds": {key: part["wall_seeds"] for key, part in parts.items()},
        "split_samples": {key: part["records"] for key, part in parts.items()},
    }

    # 測試牌山只記在來源資訊中，留待訓練完成後評測
    return TrainingSplit(
        train=dataset(selected),
        val=dataset(plan["val"]),
        source=source,
        config=plan["training_config"],
    )


class _PackedSamples(Dataset):
    def __init__(self):
        self.rows = bytearray()
        self.remaining = array("f")

    def append(self, sample: TrainingSample) -> None:
        # 牌數與座位以整數保存，剩餘牌比例保留 float32
        counts = bytes(map(int, sample.features[:-1]))
        if tuple(counts) != sample.features[:-1]:
            raise ValueError("特徵格式已變更，無法無損儲存")

        self.rows.extend(counts)
        # 末欄先填 0，讀取時再填回另存的剩餘牌比例
        self.rows.append(0)
        self.rows.extend(sample.action_mask)
        self.rows.append(sample.action_index)
        self.remaining.append(sample.features[-1])

    def __len__(self):
        return len(self.remaining)

    def __getitem__(self, i):
        # 支援單筆與整批索引，減少逐筆建立張量的成本
        row = torch.frombuffer(self.rows, dtype=torch.uint8).view(len(self), -1)[i]
        features = row[..., :FEATURE_SIZE].float()
        features[..., -1] = torch.frombuffer(self.remaining, dtype=torch.float32)[i]

        return {
            "features": features,
            "action_mask": row[..., FEATURE_SIZE:-1].bool(),
            "action_index": row[..., -1].long(),
        }


def load_w13_split(root: Path = ROOT) -> TrainingSplit:
    parts = {"train": _PackedSamples(), "val": _PackedSamples()}

    def collect(key, sample):
        # 測試集保留至模型評測階段
        if key != "test":
            parts[key].append(sample)
            if key == "train" and len(parts[key]) % 100_000 == 0:
                print(f"已編碼 {len(parts[key]):,} 筆", flush=True)

    # 全部分檔驗證通過後才允許訓練
    audit = audit_batches(root, target=TARGET, on_sample=collect)
    if not audit["ready"]:
        raise ValueError(f"10m 訓練資料還差 {audit['missing']:,} 筆")

    stats = audit["splits"]
    source = {
        "group": "10m",
        "teacher": audit["teacher"],
        "schema_version": SCHEMA_VERSION,
        "shards": [audit["w11"]] + [
            {"file": k, "sha256": v} for k, v in audit["shards"].items()
        ],
        "wall_seeds": {k: v["wall_seeds"] for k, v in stats.items()},
        "split_samples": {k: v["records"] for k, v in stats.items()},
        "teacher_ratio": stats["train"]["ratio"],
    }
    return TrainingSplit(parts["train"], parts["val"], source, BC_CONFIG.copy())

if __name__ == "__main__":
    plan = build_w12_split(W12_MANIFEST)
    for target, group in plan["train"].items():
        print(f"目標 {int(target):,}｜可用訓練 {group['records']:,}｜還差 {group['missing']:,}")
    print(f"驗證 {plan['val']['records']:,}｜測試 {plan['test']['records']:,}"
          f"｜掃描與驗證 {plan['records_per_second']:,} 筆/秒")

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = reports / f"w12_split_{stamp}.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
    print(f"切分報告：{output}")