import argparse
import json
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from pydantic import TypeAdapter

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


def decode_record(row: dict, teacher: str) -> DecisionRecord:
    if row["data_gen_version"] != DATA_GEN_VERSION:
        raise ValueError(f"資料生成版本不符：{row['data_gen_version']}")
    if row["strategy_version"] != teacher:
        raise ValueError(f"教師版本不符：預期 {teacher}，實際 {row['strategy_version']}")

    seed = row["base_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("base_seed 必須是非負整數")

    candidates = row["legal_actions"]
    if not isinstance(candidates, list):
        raise ValueError("legal_actions 必須是清單")

    # 在型別轉換前檢查雙方，再比對包含吃牌組合與槓型的完整動作。
    chosen = row["action"]
    validate_action_tiles(chosen)
    for candidate in candidates:
        validate_action_tiles(candidate)

    try:
        selected = candidates.index(chosen)
    except ValueError as error:
        raise ValueError("實選動作不在合法清單內") from error

    actions = LEGAL_ACTIONS.validate_python(candidates)
    return DecisionRecord(
        game_id=row["game_id"],
        decision_id=row["decision_id"],
        observation=OBSERVATION.validate_python(row["observation"]),
        legal_actions=actions,
        decision=Decision(action=actions[selected], score=0.0, reason="規則牌譜"),
        strategy_version=teacher,
        rule_version=validate_record_ruleset_version(row),
        wall_seed=seed,
    )


def convert_batch(source: Path, output: Path, teacher: str = W11_TEACHER) -> int:
    if not source.exists():
        raise FileNotFoundError(source)

    files = sorted(source.rglob("vlog_bc_batch_*.jsonl")) if source.is_dir() else [source]
    if not files:
        raise ValueError(f"找不到規則分檔：{source}")

    location = str(source)

    def records() -> Iterator[DecisionRecord]:
        nonlocal location
        for path in files:
            with path.open("rb") as stream:
                for line_no, line in enumerate(stream, 1):
                    location = f"{path}:{line_no}"
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("每行必須是一筆 JSON 物件")

                    location += f" 局號={row.get('game_id')} 步號={row.get('decision_id')}"
                    yield decode_record(row, teacher)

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