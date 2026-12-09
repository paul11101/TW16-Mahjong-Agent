import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.control.model_adapter import build_policy
from src.strategy.encoder import encode_observation
from src.strategy.evaluation_plan import EvaluationGame, make_table_policies
from src.strategy.self_play import record_round
from src.strategy.train_ddqn import QNetwork
from src.strategy.train_vlog_bc import training_device

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "exports" / "strategy"


def save_loss_curve(history, path):
    losses = [row["loss"] for row in history]
    updates = [row["update"] for row in history]

    if not losses or not all(math.isfinite(loss) and loss >= 0 for loss in losses):
        raise ValueError("Day 4 的 loss 記錄無效")

    if updates != list(range(1, len(history) + 1)):
        raise ValueError("Day 4 更新編號不連續")

    top = max(losses) or 1.0
    points = [
        (55 + 520 * i / max(1, len(losses) - 1), 235 - 200 * loss / top)
        for i, loss in enumerate(losses)
    ]
    line = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    dots = "".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3"/>' for x, y in points)

    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="630" height="280">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<path d="M55 35V235H575" fill="none" stroke="black"/>'
        f'<text x="5" y="39">{top:.3g}</text><text x="36" y="239">0</text>'
        '<text x="55" y="20">Batch loss</text><text x="285" y="266">Update</text>'
        f'<text x="53" y="254">1</text><text x="571" y="254">{updates[-1]}</text>'
        f'<polyline points="{line}" fill="none" stroke="#28649b" stroke-width="2"/>'
        f'<g fill="#28649b">{dots}</g></svg>',
        encoding="utf-8",
    )


def export_v0(checkpoint: Path) -> Path:
    device = training_device("cuda")
    print(f"匯出與驗證裝置:{device} ({torch.cuda.get_device_name(device)}) ", flush=True)

    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    model = QNetwork().to(device).eval()
    # Day 4 的 online 欄位保存訓練後的線上網路權重。
    model.load_state_dict(saved["online"])

    folder = EXPORTS / "ddqn_v0" / checkpoint.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        path = staging / "ddqn_v0.pt"
        save_loss_curve(saved["history"], staging / "loss.svg")
        torch.jit.script(model).save(str(path))

        policy = build_policy("model", checkpoint=path, device=str(device))
        game = EvaluationGame(0, 0)
        policies = list(make_table_policies(game, "baseline_v1"))
        policies[game.agent_seat] = policy
        _, records = record_round(game, policies)

        if policy.fallback_decisions or not policy.model_decisions:
            raise ValueError("匯出模型未通過合法出牌驗證")

        obs = next(r.observation for r in records if r.observation.seat == game.agent_seat)
        features = torch.tensor([encode_observation(obs)], dtype=torch.float32, device=device)

        # 以同一筆牌局觀測比對匯出前後所有動作的 Q 值。
        with torch.inference_mode():
            loaded = torch.jit.load(str(path), map_location=device).eval()
            expected = model(features)
            actual = loaded(features)
            if actual.shape != (1, 125) or not torch.isfinite(actual).all().item():
                raise ValueError("模型輸出的形狀或數值無效")

            torch.testing.assert_close(actual, expected)
            max_error = (actual - expected).abs().max().item()

        report = {
            "version": "ddqn_v0",
            "output": "raw_q_values",
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "source_run": checkpoint.parent.name,
            "source_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "model_sha256": policy.checkpoint_sha256,
            "torch_version": str(torch.__version__),
            "reload_max_abs_error": max_error,
            "smoke_model_decisions": policy.model_decisions,
            "fallback_decisions": policy.fallback_decisions,
            "history": saved["history"],
        }
        (staging / "training.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )

        for name in ("ddqn_v0.pt", "loss.svg", "training.json"):
            (staging / name).replace(folder / name)

    print(f"回饋最大絕對誤差: {max_error:.8g}")

    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description="封存 Day 4 的 DDQN 權重與曲線")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    path = args.checkpoint
    if path is None:
        matches = sorted(EXPORTS.glob("ddqn_day4_*/last.pt"))
        if len(matches) != 1:
            parser.error(f"親用 --checkpoint 指定 Day 4 的 last.pt，找到:{matches}")

        path = matches[0]

    print(f"已封存:{export_v0(path)}")


if __name__ == "__main__":
    main()