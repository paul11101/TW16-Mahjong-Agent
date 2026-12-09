import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from src.control.model_adapter import build_policy
from src.rules.rule import RulesetConfig
from src.strategy.evaluation_metrics import discard_tenpai_counts
from src.strategy.evaluation_plan import EvaluationGame, build_evaluation_games, make_table_policies
from src.strategy.self_play import record_round
from src.strategy.train_vlog_bc import training_device

ROOT = Path(__file__).resolve().parents[2]
REPORTS = {
    "bc_v1": "bc_v1_eval_20261201_194358_682638.json",
    "bc_v2": "bc_v2_eval_20261201_194543_609725.json",
}


def replay_game(model, game, config, expected_result):
    # 保留原本三家的策略與座位，只把受測座位換成對應版本的模型。
    policies = list(make_table_policies(game, "baseline_v1"))
    policies[game.agent_seat] = model
    result, records = record_round(game, policies, config)

    if result.to_dict() != expected_result:
        raise ValueError(f"重播結算與 W10 原始紀錄不同：{game}")
    # 計數器會跨局累計，任何一筆 Baseline 代打都會使回放失效。
    if model.fallback_decisions:
        raise ValueError(f"模型重播時發生代打：{game}")

    return discard_tenpai_counts(records, game.agent_seat)


def replay_version(version: str, device: torch.device) -> None:
    folder = ROOT / "reports"
    ref = json.loads((folder / REPORTS[version]).read_text(encoding="utf-8"))
    run = ref["evaluation"]
    rows = run["rounds"]
    games = [EvaluationGame(**row["game"]) for row in rows]

    # 核對 W10 的 250 個牌山及四座輪換，避免漏局或重複計入。
    expected_games = set(build_evaluation_games(range(250)))
    if (
        not ref["valid_model_run"]
        or ref["fallback_decisions"]
        or not run["complete"]
        or run["failed"]
        or run["completed"] != 1000
        or run["planned"] != 1000
        or len(games) != 1000
        or set(games) != expected_games
    ):
        raise ValueError(f"{version} 缺少完整的 W10 固定牌局")

    checkpoint = ROOT / "exports" / "strategy" / version / f"{version}.pt"
    model = build_policy("model", checkpoint=checkpoint, device=str(device))
    if model.checkpoint_sha256 != ref["model_sha256"]:
        raise ValueError(f"{version} 權重雜湊與 W10 不符")

    config = RulesetConfig.model_validate(ref["rules"])
    kept = eligible = 0
    details = []

    for index, (game, row) in enumerate(zip(games, rows), 1):
        round_kept, round_eligible = replay_game(model, game, config, row["result"])
        kept += round_kept
        eligible += round_eligible
        details.append({
            "game": row["game"],
            "kept": round_kept,
            "eligible": round_eligible,
        })

        if index % 50 == 0:
            print(f"{version}：已重播 {index}/{len(rows)} 局", flush=True)

    # 除了逐局結算，整批模型的決策總數也要與 W10 相同。
    if model.model_decisions != ref["model_decisions"]:
        raise ValueError(f"{version} 決策筆數與 W10 不符")

    # 各局先加總分子與分母；整批沒有有效配對時顯示 N/A。
    rate = kept / eligible if eligible else None
    report = {
        "model": version,
        "model_sha256": model.checkpoint_sha256,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "source_report": REPORTS[version],
        "games": len(games),
        "kept": kept,
        "eligible": eligible,
        "tenpai_retention_rate": rate,
        "rounds": details,
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = folder / f"w10_{version}_tenpai_{stamp}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    label = "N/A" if rate is None else f"{rate:.2%}"
    print(f"{version} 聽牌維持率：{kept}/{eligible}（{label}）")
    print(f"報告位置：{output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="重播 W10 牌局並計算聽牌維持率")
    parser.add_argument("--version", choices=REPORTS)
    args = parser.parse_args()

    device = training_device("cuda")
    print(f"W10 模型推論裝置：{device}（{torch.cuda.get_device_name(device)}）", flush=True)

    versions = [args.version] if args.version else REPORTS
    for version in versions:
        replay_version(version, device)


if __name__ == "__main__":
    main()