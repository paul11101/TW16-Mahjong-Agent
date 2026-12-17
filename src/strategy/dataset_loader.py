import json
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, closing
from datetime import datetime
from hashlib import sha256
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.control.release import sha256_file
from src.control.util import atomic_write_json
from .convert_batch import ROOT, W11_TEACHER, approved_shards, read_json, validate_source
from .training_sample import TrainingSample


# 將單筆訓練樣本轉成 PyTorch 張量
def _decode_sample(line: bytes) -> dict:
    sample = TrainingSample.from_dict(json.loads(line.decode("utf-8")))
    features = torch.tensor(sample.features, dtype=torch.float32)

    # 避免轉成 float32 後發生數值溢位
    if not torch.isfinite(features).all():
        raise ValueError("features exceed float32 range")

    return {
        "game_id": sample.game_id,
        "decision_id": sample.decision_id,
        "features": features,
        "action_mask": torch.tensor(sample.action_mask, dtype=torch.bool),
        "action_index": torch.tensor(sample.action_index, dtype=torch.long),
    }


# 單檔與多分檔共用批次讀取，依取樣順序回傳。
class _BatchDataset(Dataset):
    def _location(self, index: int) -> tuple[Path, int, int]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> dict:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        rows, streams = [], {}
        with ExitStack() as stack:
            for index in indices:
                path, offset, line_no = self._location(index)
                if path not in streams:
                    streams[path] = stack.enter_context(path.open("rb"))
                stream = streams[path]
                stream.seek(offset)
                try:
                    rows.append(_decode_sample(stream.readline()))
                except ValueError as error:
                    raise ValueError(f"{path}:line {line_no}: {error}") from error
        return rows


class DecisionDataset(_BatchDataset):
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.offsets: list[int] = []
        offset = 0
        with self.path.open("rb") as stream:
            for line in stream:
                self.offsets.append(offset)
                offset += len(line)
        if not self.offsets:
            raise ValueError("dataset is empty")

    def __len__(self) -> int:
        return len(self.offsets)

    def _location(self, index: int) -> tuple[Path, int, int]:
        return self.path, self.offsets[index], index % len(self) + 1


class ShardDataset(_BatchDataset):
    def __init__(self, locations: list[tuple[Path, int, int]]):
        self.locations = locations

    def __len__(self) -> int:
        return len(self.locations)

    def _location(self, index: int) -> tuple[Path, int, int]:
        return self.locations[index]


# 分檔只讀一次，同步核對原始位元組。
def verified_lines(path: Path, expected: str) -> Iterator[bytes]:
    digest = sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield line
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} 的 SHA-256 與清單不符")


def reserved_splits(config: dict) -> dict[int, str]:
    val, test = config["val_seeds"], config["test_seeds"]
    split = {s: key for key in ("val", "test") for s in config[key + "_seeds"]}
    if (not val or not test or len(split) != len(val) + len(test)
            or any(type(s) is not int or s < 0 for s in split)):
        raise ValueError("驗證與測試牌山必須各自非空、有效且不重複")
    return split


TARGET = 10_000_000


def audit_w13(root: Path = ROOT) -> dict:
    data = root / "data"
    config = read_json(root / "configs/w12_shards.json")
    split = reserved_splits(config)
    first, *others = config["shards"]
    remaining_w11 = sum(1 for _ in verified_lines(root / first["file"], first["sha256"]))
    for item in others:
        if sha256_file(root / item["file"]) != item["sha256"]:
            raise ValueError(f"W12 樣本雜湊不符：{item['file']}")

    sources = approved_shards(data)
    stats = {k: {"games": 0, "styles": Counter()} for k in ("train", "val", "test")}
    games, seeds = set(), set()
    paths = [(p, None) for p in sorted((data / "batch_w11").rglob("vlog_bc_batch_*.jsonl"))]
    paths.extend((folder / name, item) for name, (folder, item) in sources.items())

    # 一次統計完整牌局與各教師的實際決策數。
    for path, item in paths:
        count = total = 0
        lines = verified_lines(path, item["sha256"]) if item else path.open("rb")
        with closing(lines):
            groups = groupby(map(json.loads, lines), itemgetter("game_id", "base_seed"))
            for (game, seed), rows in groups:
                if game in games or seed in seeds or (item and seed in split):
                    raise ValueError(f"局號或牌山衝突：{game}")
                games.add(game)
                seeds.add(seed)
                part = stats[split.get(seed, "train")]
                part["games"] += 1
                count += 1
                end = None
                for i, row in enumerate(rows):
                    if end is not None or row["decision_id"] != str(i):
                        raise ValueError(f"決策步號不符：{game}")
                    validate_source(row, W11_TEACHER)
                    part["styles"][row["bot_style"]] += 1
                    total += 1
                    end = row["game_metadata"].get("terminal")
                if not end or end["completed"] is not True or end["decision_count"] != i + 1:
                    raise ValueError(f"非完整牌局：{game}")
        if not count:
            raise ValueError(f"分檔沒有完整牌局：{path}")
        if item is None:
            remaining_w11 -= total
        elif (count, total) != (item["complete_games"], item["effective_decisions"]):
            raise ValueError(f"分檔局數或筆數不符：{path}")
    if remaining_w11 or not split.keys() <= seeds:
        raise ValueError("W11 決策數或保留牌山不符")
    for part in stats.values():
        counts = part["styles"]
        part["records"] = counts.total()
        part["ratio"] = {k: round(v / part["records"], 6) for k, v in sorted(counts.items())}
    gap = max(0, TARGET - stats["train"]["records"])
    return {"teacher": W11_TEACHER, "splits": stats, "target": TARGET, "missing": gap,
            "ready": gap == 0, "shards": {k: r["sha256"] for k, (_, r) in sources.items()}}


if __name__ == "__main__":
    result = audit_w13()
    for key, part in result["splits"].items():
        ratios = " ".join(f"{k} {v:.2%}" for k, v in part["ratio"].items())
        print(f"{key}｜{part['games']:,} 局｜{part['records']:,} 筆｜{ratios}")
    print(f"可開訓：{result['ready']}｜距離千萬還差 {result['missing']:,} 筆")
    output = ROOT / "reports" / f"w13_inventory_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    print("報告", atomic_write_json(output, result))
