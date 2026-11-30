import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.control.release import sha256_file
from src.strategy.action_mask import ACTION_SPACE_SIZE
from src.strategy.feature_spec import FEATURE_SIZE
from src.strategy.train_vlog_bc import DEFAULT_RUNS
from src.strategy.training_sample import SCHEMA_VERSION
from src.strategy.vlog_executor import build_executor


def export_bc(checkpoint: Path, output_dir: Path | None = None) -> Path:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

    # 舊版權重沒有記錄模型版本，沿用 bc_v1 的架構。
    version = saved.get("model_version", "bc_v1")
    model = build_executor(version)
    if output_dir is None:
        output_dir = DEFAULT_RUNS / version
    if output_dir.exists():
        raise FileExistsError(f"輸出目錄已存在：{output_dir}")
    if saved["source"]["schema_version"] != SCHEMA_VERSION:
        raise ValueError("checkpoint schema mismatch")

    history = saved["history"]
    if not history or history[-1]["epoch"] != saved["epoch"]:
        raise ValueError("checkpoint history mismatch")

    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        artifact = stage / f"{version}.pt"
        torch.jit.save(torch.jit.script(model), str(artifact))

        # 用整合端的載入方式回讀，分別核對單筆與四筆輸出。
        loaded = torch.jit.load(str(artifact), map_location="cpu").eval()
        rng = torch.Generator().manual_seed(42)
        max_abs_error = 0.0
        with torch.inference_mode():
            for size in (1, 4):
                features = torch.rand(size, FEATURE_SIZE, generator=rng, dtype=torch.float32)
                logits = loaded(features)
                if logits.shape != (size, ACTION_SPACE_SIZE) or not torch.isfinite(logits).all():
                    raise ValueError("invalid exported logits")
                expected = model(features)
                torch.testing.assert_close(logits, expected)
                # 取兩個批次中所有動作分數的最大絕對誤差，寫入匯出紀錄。
                max_abs_error = max(max_abs_error, (logits - expected).abs().max().item())

        report = {
            "model": artifact.name,
            "model_version": version,
            "torch_version": str(torch.__version__),
            "output_type": "raw_logits",
            "export_max_abs_error": max_abs_error,
            "model_sha256": sha256_file(artifact),
            "epoch": saved["epoch"],
            "config": saved["config"],
            "source": saved["source"],
            "history": history,
        }
        (stage / "training.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # 權重回讀比對通過且紀錄寫完後，才發布整個目錄。
        stage.rename(output_dir)

    return output_dir / artifact.name


def _find_checkpoint(runs_dir: Path) -> Path:
    # 訓練可另外指定子目錄，以權重內的版本區分 v1 與 v2。
    runs = sorted(runs_dir.rglob("vlog_bc_*/last.pt"))
    if not runs:
        raise ValueError(f"在 {runs_dir} 找不到 last.pt，請用 --checkpoint 指定權重")
    if len(runs) == 1:
        return runs[0]

    v2_runs = []
    for path in runs:
        # 篩選版本時只讀取中繼資料，避免逐份載入權重張量。
        saved = torch.load(path, map_location="meta", weights_only=True)
        version = saved.get("model_version", "bc_v1")
        if version == "bc_v2":
            v2_runs.append(path)
        elif version != "bc_v1":
            raise ValueError(f"{path} 使用未知模型版本 {version}，請用 --checkpoint 指定權重")

    # 優先選用 v2；同版本有多份權重時，由呼叫端明確指定。
    candidates = v2_runs or runs
    if len(candidates) == 1:
        return candidates[0]
    paths = "\n".join(str(path) for path in candidates)
    raise ValueError(f"有多份同版本權重，請用 --checkpoint 指定其中一份：\n{paths}")


def main() -> None:
    parser = argparse.ArgumentParser(description="匯出台麻 VLOG-BC 模型與訓練紀錄")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint is None:
        try:
            checkpoint = _find_checkpoint(DEFAULT_RUNS)
        except ValueError as error:
            parser.error(str(error))

    model_path = export_bc(checkpoint, args.output_dir)
    print(f"正式模型：{model_path.resolve()}")
    print(f"訓練紀錄：{model_path.with_name('training.json').resolve()}")


if __name__ == "__main__":
    main()