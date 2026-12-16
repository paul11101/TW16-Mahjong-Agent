import argparse
import json
from datetime import datetime
from pathlib import Path

from src.control.model_adapter import build_policy
from src.rules.rule import RulesetConfig
from src.strategy.evaluation_plan import DEFAULT_SEEDS, build_evaluation_games
from src.strategy.run_evaluation import evaluate_policy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "exports" / "strategy" / "bc_v1" / "bc_v1.pt"

def evaluate_checkpoint(checkpoint: Path, seed_count: int) -> dict:
    # 每個牌山輪換四個受測座位，三家對手沿用評測設定。
    games = build_evaluation_games(range(seed_count))
    config = RulesetConfig()
    # 整批共用同一個模型，累計各局的模型決策與代打次數。
    model = build_policy("model", checkpoint=checkpoint)
    run = evaluate_policy(
        model.strategy_version,
        games,
        config=config,
        progress=True,
        policy_factory=lambda _: model,
    )

    return {
        "model_sha256": model.checkpoint_sha256,
        "rules": config.model_dump(),
        "evaluation": run,
        "model_decisions": model.model_decisions,
        "fallback_decisions": model.fallback_decisions,
        "fallback_reasons": dict(model.fallback_reasons),
        # 所有牌局完成、有模型決策且代打為零，才列為有效的模型成績。
        "valid_model_run": (
            run["complete"] and model.model_decisions > 0 and model.fallback_decisions == 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="固定牌山評測 VLOG-BC 模型")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed-count", type=int, default=len(DEFAULT_SEEDS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count 必須大於 0")

    report = evaluate_checkpoint(args.checkpoint, args.seed_count)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or ROOT / "reports" / f"{args.checkpoint.stem}_eval_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    run = report["evaluation"]
    print(f"完成 {run['completed']}/{run['planned']} 局，失敗 {run['failed']} 局，"
          f"Baseline 代打 {report['fallback_decisions']} 次")
    print(f"報告已儲存：{output.resolve()}")
    if not report["valid_model_run"]:
        print("本次未取得完整的純模型成績，請查看報告中的錯誤與代打原因。")
        return 1

    stats = run["summary"]
    print(f"胡牌率 {stats['win_rate']:.1%}，放槍率 {stats['deal_in_rate']:.1%}，"
          f"平均淨得分 {stats['mean_score']:.2f}，流局 {stats['draws']} 局")
    return 0


def evaluate_group(path, games, config, device):
    from src.control.model_adapter import ModelPolicy, TorchScriptBackend
    from src.strategy.evaluation_plan import EvaluationGame

    backend = TorchScriptBackend(path, device=str(device))
    policies = {}

    # 共用模型權重，每局分開累計決策與代打
    def factory(game):
        policy = ModelPolicy(backend, model_version=path.stem)
        policies[game] = policy
        return policy

    run = evaluate_policy(
        path.stem, games, config=config,
        progress=True, policy_factory=factory,
    )

    scores = {}
    for row in run["rounds"] + run["errors"]:
        game = EvaluationGame(**row["game"])
        policy = policies.get(game)

        row["model_decisions"] = policy.model_decisions if policy else 0
        row["fallback_decisions"] = policy.fallback_decisions if policy else 0

        if row["fallback_decisions"]:
            row["fallback_reasons"] = dict(policy.fallback_reasons)

        # 完成結算且全程由模型決策才列入純模型成績
        row["pure"] = (
            "result" in row
            and row["model_decisions"] > 0
            and row["fallback_decisions"] == 0
        )

        if row["pure"]:
            scores[game] = row["result"]["score_delta"][str(game.agent_seat)]

    if len(scores) != len(games):
        run["summary"] = None

    run["pure_games"] = len(scores)
    run["fallback_games"] = sum(
        p.fallback_decisions > 0 for p in policies.values()
    )
    run["fallback_decisions"] = sum(
        p.fallback_decisions for p in policies.values()
    )
    run["pure_total_score"] = sum(scores.values())
    run["pure_mean_score"] = sum(scores.values()) / len(scores) if scores else None

    return run, scores


def compare_scores(games, small, large):
    # 配對條件包含牌山、受測座位、莊家及對手
    paired = small.keys() & large.keys()
    valid = paired == set(games) and bool(games)

    delta = sum(large[g] - small[g] for g in paired) / len(games) if valid else None

    return {
        "paired_games": len(paired),
        "missing_pairs": len(games) - len(paired),
        "valid_comparison": valid,
        "mean_delta_1m_minus_100k": delta,
    }


def w12_main(argv):
    import torch

    from src.control.release import sha256_file
    from src.control.util import atomic_write_json
    from src.strategy.export_w12 import export_w12
    from src.strategy.train_vlog_bc import training_device

    parser = argparse.ArgumentParser(description="W12 模型匯出與同牌山評測")
    parser.add_argument("--small", required=True)
    parser.add_argument("--large", required=True)
    parser.add_argument("--ddqn", required=True)
    parser.add_argument(
        "--samples", type=Path,
        default=ROOT / "data/strategy/W12/W12_expected_actions.zip",
    )
    args = parser.parse_args(argv)

    device = training_device("cuda")
    print(f"推論裝置：{device}（{torch.cuda.get_device_name(device)}）", flush=True)

    root = ROOT / "exports/strategy/W12"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = root / f"release_{stamp}"

    bc = {
        "100k": root / args.small,
        "1m": root / args.large,
    }

    release = export_w12(
        bc, root / args.ddqn, args.samples,
        folder, DEFAULT_SEEDS, device,
    )

    print(f"匯出目錄：{folder}")
    print(f"DDQN 混合版：{release['mixed']}")

    # 固定牌山、座位、規則與三家對手
    config = RulesetConfig()
    games = build_evaluation_games(DEFAULT_SEEDS)
    runs, scores = {}, {}

    for group in bc:
        info = release["models"][group]
        path = folder / info["file"]

        if sha256_file(path) != info["model_sha256"]:
            raise ValueError(f"{group} 匯出模型雜湊不符")

        run, values = evaluate_group(path, games, config, device)
        run["model_sha256"] = info["model_sha256"]
        runs[group], scores[group] = run, values

        print(
            f"{group}｜純模型 {len(values)}/{len(games)} 局"
            f"｜失敗 {run['failed']} 局"
            f"｜代打 {run['fallback_games']} 局共 {run['fallback_decisions']} 次"
            f"｜總淨分 {run['pure_total_score']:+d}"
        )

        if len(values) == len(games):
            stats = run["summary"]
            print(
                f"胡牌 {stats['wins']} ({stats['win_rate']:.1%})"
                f"｜放槍 {stats['deal_ins']} ({stats['deal_in_rate']:.1%})"
                f"｜流局 {stats['draws']}"
                f"｜平均淨分 {stats['mean_score']:+.2f}"
            )

    # 缺少配對牌局時保留紀錄，暫不計算正式差距
    report = compare_scores(games, scores["100k"], scores["1m"])
    report.update(
        release=folder.name,
        rules=config.model_dump(),
        runs=runs,
        ddqn_mixed=release["mixed"],
    )

    path = ROOT / "reports" / f"w12_comparison_{stamp}.json"
    atomic_write_json(path, report)

    print(f"有效配對 {report['paired_games']}/{len(games)}")
    print(f"比較報告：{path}")

    if not report["valid_comparison"]:
        print("配對不完整，不採計兩版差距。")
        return 1

    print(f"百萬組減十萬組，每局平均淨分差 {report['mean_delta_1m_minus_100k']:+.2f}")
    return 0


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["w12"]:
        raise SystemExit(w12_main(sys.argv[2:]))

    raise SystemExit(main())