import argparse
import json
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path, PureWindowsPath

from pydantic import TypeAdapter

from src.rules.weighted_policy import BOT_STYLE_PRESETS
from src.strategy.data_generation_version import DATA_GEN_VERSION
from src.strategy.dataset_builder import DecisionRecord, write_dataset
from src.strategy.interfaces import Decision, LegalAction, Observation
from src.strategy.ruleset_validation import validate_record_ruleset_version

ROOT = Path(__file__).resolve().parents[2]
W11_TEACHER = "baseline_style_wrapper_v1"
OBSERVATION = TypeAdapter(Observation)
LEGAL_ACTIONS = TypeAdapter(tuple[LegalAction, ...])


def validate_action_tiles(action: dict) -> None:
    if not isinstance(action, dict):
        raise ValueError("動作必須是 JSON 物件")

    # 牌號只能是 0～33 的整數，避免把 true 當成牌號 1。
    tile = action["tile"]
    if tile is not None and (type(tile) is not int or not 0 <= tile < 34):
        raise ValueError("tile 必須是有效牌號或 null")

    tiles = action["tiles"]
    if not isinstance(tiles, list) or any(
        type(t) is not int or not 0 <= t < 34 for t in tiles
    ):
        raise ValueError("tiles 必須是有效牌號的清單")


# 盤點和轉檔共用來源檢查，不必為統計重建整個牌面。
def validate_source(row: dict, teacher: str) -> tuple[int, str]:
    if row["data_gen_version"] != DATA_GEN_VERSION:
        raise ValueError(f"資料生成版本不符：{row['data_gen_version']}")
    if row["strategy_version"] != teacher:
        raise ValueError(f"教師版本不符：預期 {teacher}，實際 {row['strategy_version']}")

    seed = row["base_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("base_seed 必須是非負整數")
    if teacher == W11_TEACHER:
        seat = row["observation"]["seat"]
        styles = row["game_metadata"]["bot_styles"]
        if (type(seat) is not int or not 0 <= seat < 4
                or not isinstance(styles, list) or len(styles) != 4
                or row["bot_style"] not in BOT_STYLE_PRESETS or row["bot_style"] != styles[seat]):
            raise ValueError("教師風格與座位不符")
    return seed, validate_record_ruleset_version(row)


def validate_decision(row: dict, teacher: str) -> tuple[int, str, int]:
    seed, rule_version = validate_source(row, teacher)
    candidates = row["legal_actions"]
    if not isinstance(candidates, list):
        raise ValueError("legal_actions 必須是清單")

    # 在型別轉換前檢查雙方，再比對包含吃牌組合與槓型的完整動作。
    chosen = row["action"]
    validate_action_tiles(chosen)
    for candidate in candidates:
        validate_action_tiles(candidate)

    try:
        return seed, rule_version, candidates.index(chosen)
    except ValueError as error:
        raise ValueError("實選動作不在合法清單內") from error


def decode_record(row: dict, teacher: str) -> DecisionRecord:
    seed, rule_version, selected = validate_decision(row, teacher)
    actions = LEGAL_ACTIONS.validate_python(row["legal_actions"])
    return DecisionRecord(
        game_id=row["game_id"],
        decision_id=row["decision_id"],
        observation=OBSERVATION.validate_python(row["observation"]),
        legal_actions=actions,
        decision=Decision(action=actions[selected], score=0.0, reason="規則牌譜"),
        strategy_version=teacher,
        rule_version=rule_version,
        wall_seed=seed,
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _shard_index(manifest: dict) -> dict:
    if manifest["teacher"]["version"] != W11_TEACHER:
        raise ValueError("分檔教師版本不符")
    index = {}
    for row in manifest["shards"]:
        path = PureWindowsPath(row["file"])
        name = path.as_posix()
        if path.anchor or ".." in path.parts or not path.name or name in index:
            raise ValueError(f"無效或重複的分檔路徑：{name}")
        index[name] = row
    return index


def approved_shards(data: Path) -> dict:
    base, extra = data / "raw_million_shards", data / "raw_10m_shards"
    old = read_json(base / "validation_summary.json")
    files = {name: (base, row) for name, row in _shard_index(old).items()}
    if old["delivery_ready"] is not True or len(files) != old["sha256_verified_shards"]:
        raise ValueError("W12 驗證清單不符")
    if not extra.exists():
        return files

    report = read_json(extra / "handoff.json")
    manifest = read_json(extra / "manifest.json")
    index = _shard_index(manifest)
    if report["teacher_version"] != W11_TEACHER:
        raise ValueError("交接教師版本不符")

    # 交接路徑來自不同電腦，按最長的相對路徑比對。
    known = index.keys() | files.keys()

    def match(row):
        parts = PureWindowsPath(row["path"]).parts
        for i in range(len(parts)):
            name = "/".join(parts[i:])
            if name in known:
                return name
        return None

    rejected = {match(r) for r in report["isolated_bad_files"]}
    for name in rejected:
        files.pop(name, None)
    rows = report["readable_normal_files"]
    accepted = {match(r): r for r in rows}
    if len(accepted) != report["readable_file_count"] or len(accepted) != len(rows):
        raise ValueError("交接分檔數不符或重複")
    for name, row in accepted.items():
        if name not in index or name in rejected:
            raise ValueError(f"交接檔缺漏或已隔離：{row['path']}")
        item = index[name]
        if (row["games"], row["effective_decisions"]) != (
                item["complete_games"], item["effective_decisions"]):
            raise ValueError(f"交接局數或筆數不符：{name}")
        if name in files and files[name][1]["sha256"] != item["sha256"]:
            raise ValueError(f"同名分檔 SHA-256 改變：{name}")
        if name not in files or (extra / name).is_file():
            files[name] = (extra, item)
    return files


# 盤點與轉換必須採用相同的分檔順序。
def batch_paths(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(source)
    paths = sorted(source.rglob("vlog_bc_batch_*.jsonl")) if source.is_dir() else [source]
    if not paths:
        raise ValueError(f"找不到規則分檔：{source}")
    return paths


def batch_rows(path: Path, lines: Iterable[bytes]) -> Iterator[tuple[str, dict]]:
    n = 0
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}:{n} {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{n} 每行必須是一筆 JSON 物件")
        yield f"{path}:{n} 局號={row.get('game_id')} 步號={row.get('decision_id')}", row
    if not n:
        raise ValueError(f"空分檔：{path}")


def convert_batch(source: Path, output: Path, teacher: str = W11_TEACHER) -> int:
    paths = batch_paths(source)
    location = str(source)

    def records() -> Iterator[DecisionRecord]:
        nonlocal location
        for path in paths:
            with path.open("rb") as stream:
                for location, row in batch_rows(path, stream):
                    yield decode_record(row, teacher)
                    location = str(path)

    # 保留當前位置，編碼失敗時可直接找到原始牌譜。
    with closing(records()) as rows:
        try:
            return write_dataset(rows, output)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{location}：{error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="將規則牌譜轉成 BC 訓練樣本")
    parser.add_argument("--source", type=Path, default=ROOT / "data/batch_w11")
    parser.add_argument("--output", type=Path, default=ROOT / "data/strategy/W12/w11_samples.jsonl")

    teachers = parser.add_mutually_exclusive_group()
    teachers.add_argument("teacher", nargs="?", default=W11_TEACHER)
    teachers.add_argument("--teacher", dest="teacher_option")
    args = parser.parse_args()

    teacher = args.teacher_option if args.teacher_option is not None else args.teacher
    count = convert_batch(args.source, args.output, teacher)
    print(f"教師 {teacher}，已轉換 {count:,} 筆：{args.output.resolve()}")


if __name__ == "__main__":
    main()
