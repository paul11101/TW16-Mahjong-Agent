import argparse
from itertools import count
from pathlib import Path
from typing import Iterator

from src.rules.rule import RulesetConfig
from src.strategy.action_policy import ActionPolicy
from src.strategy.dataset_builder import DecisionRecord, write_dataset
from src.strategy.evaluation_plan import EvaluationGame
from src.strategy.self_play import TableRecorder, record_round


# 單一教師沿用四座共用的決策紀錄格式。
class RecordingPolicy(TableRecorder):
    def __init__(self, game_id: str, seed: int, rule_version: str):
        self.teacher = ActionPolicy(include_candidate_scores=False)
        self.seed = seed
        super().__init__([self.teacher] * 4, game_id, seed, rule_version)


def generate_records(limit: int = 10000, start_seed: int = 10000) -> Iterator[DecisionRecord]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")

    if type(start_seed) is not int or start_seed < 0:
        raise ValueError("start_seed must be a non-negative integer")

    config = RulesetConfig()
    remaining = limit
    # 每局換一個種子洗牌，相同起始種子可重現同一批決策
    for seed in count(start_seed):
        teacher = ActionPolicy(include_candidate_scores=False)
        _, records = record_round(EvaluationGame(seed, 0), [teacher] * 4, config)
        batch = records[:remaining]
        yield from batch
        remaining -= len(batch)
        if remaining == 0:
            return


def main():
    parser = argparse.ArgumentParser(description="產生台麻教師決策資料集")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--start-seed", type=int, default=10000)
    args = parser.parse_args()

    folder = Path(__file__).resolve().parents[2] / "data" / "strategy"
    output = args.output or folder / f"decisions_{args.start_seed}_{args.limit}.jsonl"
    # 沿用資料集寫入流程，每筆決策轉成一行 JSON
    written = write_dataset(generate_records(args.limit, args.start_seed), output)
    print(f"已寫入 {written:,} 筆決策: {output.resolve()}")


if __name__ == "__main__":
    main()