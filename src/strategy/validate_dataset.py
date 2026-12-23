import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import closing
from hashlib import sha256
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from src.control.release import sha256_file
from src.strategy.convert_batch import (
    W11_TEACHER, approved_shards, batch_paths, batch_rows, decode_record,
    read_json, validate_decision,
)
from src.strategy.dataset_builder import record_to_sample, sample_line
from src.strategy.training_sample import TrainingSample


def validate_dataset(path: str | Path, *, min_records: int = 1) -> int:
    if type(min_records) is not int or min_records < 1:
        raise ValueError("min_records must be a positive integer")

    # 每次讀一行，只保留決策識別碼來檢查重複
    seen: set[tuple[str, str]] = set()
    with Path(path).open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                data = json.loads(line.decode("utf-8"))
                # 沿用樣本驗證，確認教師標籤指向遮罩允許的動作
                sample = TrainingSample.from_dict(data)
            except ValueError as error:
                raise ValueError(f"line {line_number}: {error}") from error

            key = (sample.game_id, sample.decision_id)
            if key in seen:
                raise ValueError(f"line {line_number}: duplicate decision {key}")
            seen.add(key)

    count = len(seen)
    if count < min_records:
        raise ValueError(f"expected at least {min_records} records, found {count}")
    return count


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


def _validated_rows(path: Path, lines: Iterable[bytes], digest, on_sample=None) -> Iterator[dict]:
    for location, row in batch_rows(path, lines):
        try:
            # 盤點時只重建 W11 樣本，訓練時共用同一次編碼
            if digest is None and on_sample is None:
                validate_decision(row, W11_TEACHER)
            else:
                sample = record_to_sample(decode_record(row, W11_TEACHER))

                if digest is not None:
                    digest.update(sample_line(sample))

                if on_sample is not None:
                    on_sample(sample)

        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{location} {error}") from error

        yield row


def _complete_games(rows: Iterator[dict]) -> Iterator[tuple[str, int, Counter[str]]]:
    for (game, seed), steps in groupby(rows, itemgetter("game_id", "base_seed")):
        styles = Counter()
        end = None
        for i, row in enumerate(steps):
            if end is not None or row["decision_id"] != str(i):
                raise ValueError(f"決策步號不符：{game}")
            styles[row["bot_style"]] += 1
            end = row["game_metadata"].get("terminal")
        if (not isinstance(end, dict) or end.get("completed") is not True
                or end.get("decision_count") != styles.total()):
            raise ValueError(f"非完整牌局：{game}")
        yield game, seed, styles


def audit_batches(root: Path, *, target: int, on_sample=None) -> dict:
    data = root / "data"
    config = read_json(root / "configs/w12_shards.json")
    split = reserved_splits(config)
    if not config["shards"]:
        raise ValueError("W12 缺少凍結樣本清單")
    for item in config["shards"]:
        if sha256_file(root / item["file"]) != item["sha256"]:
            raise ValueError(f"W12 樣本雜湊不符：{item['file']}")

    sources = approved_shards(data)
    stats = {k: {"games": 0, "styles": Counter()} for k in ("train", "val", "test")}
    games, seeds = set(), set()
    digest = sha256()

    # 沿用 W12 的驗證與測試牌山，讓各組使用相同的評測資料
    def route(sample):
        on_sample(split.get(sample.wall_seed, "train"), sample)

    # 逐檔檢查終局，避免把兩個不完整分檔拼成一局。
    def collect(path: Path, item: dict | None = None) -> None:
        count = total = 0
        lines = path.open("rb") if item is None else verified_lines(path, item["sha256"])
        with closing(lines):
            rows = _validated_rows(
                path, lines, digest if item is None else None,
                route if on_sample is not None else None,
            )

            for game, seed, styles in _complete_games(rows):
                if game in games or seed in seeds or (item is not None and seed in split):
                    raise ValueError(f"局號或牌山衝突：{game}")
                games.add(game)
                seeds.add(seed)
                part = stats[split.get(seed, "train")]
                if on_sample is not None:
                    part.setdefault("wall_seeds",[]).append(seed)

                part["games"] += 1
                part["styles"].update(styles)
                count += 1
                total += styles.total()
        if item is not None and (count, total) != (item["complete_games"], item["effective_decisions"]):
            raise ValueError(f"分檔局數或筆數不符：{path}")

    for path in batch_paths(data / "batch_w11"):
        collect(path)
    if digest.hexdigest() != config["shards"][0]["sha256"]:
        raise ValueError("W11 原始牌譜與凍結樣本不符")
    if not split.keys() <= seeds:
        raise ValueError("W11 缺少保留牌山")
    for name, (folder, item) in sources.items():
        collect(folder / name, item)

    for part in stats.values():
        counts = part["styles"]
        part["records"] = counts.total()
        part["ratio"] = {k: round(v / part["records"], 6) for k, v in sorted(counts.items())}
    gap = max(0, target - stats["train"]["records"])

    return {
        "teacher": W11_TEACHER,
        "w11": config["shards"][0],
        "splits": stats,
        "target": target,
        "missing": gap,
        "ready": gap == 0,
        "shards": {k: r["sha256"] for k, (_, r) in sources.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="逐筆驗證 JSONL 決策資料集")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--min-records", type=int, default=1)
    args = parser.parse_args()

    try:
        count = validate_dataset(args.dataset, min_records=args.min_records)
    except (OSError, ValueError) as error:
        parser.exit(1, f"驗證失敗：{error}\n")
    print(f"驗證通過：{count:,} 筆決策，所有標籤均為合法動作，無重複決策。")


if __name__ == "__main__":
    main()
