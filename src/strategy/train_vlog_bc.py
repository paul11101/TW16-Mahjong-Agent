import argparse
import math
from pathlib import Path
from tempfile import mkdtemp

import json
import os
import sys
from hashlib import sha256
from shutil import copyfile
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.control.release import sha256_file
from src.strategy.dataset_loader import DecisionDataset
from src.strategy.dataset_split import (W12_MANIFEST, load_w12_split, load_w13_split, split_v1_by_game,)
from src.strategy.freeze_dataset import DATA_DIR, DATA_FILE, VERSION
from src.strategy.training_sample import SCHEMA_VERSION
from src.strategy.vlog_executor import build_executor

DEFAULT_DATASET = DATA_DIR / VERSION / DATA_FILE
DEFAULT_RUNS = DATA_DIR.parents[1] / "exports" / "strategy"

def training_device(name: str) -> torch.device:
    # 自動模式優先使用 CUDA，無法使用時切回 CPU。
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if name not in ("cuda", "cpu"):
        raise ValueError(f"未知的訓練裝置: {name}")

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA, 但目前的 PyTorch 無法使用 CUDA")

    return torch.device(name)


def run_epoch(model: nn.Module, loader: DataLoader, optimizer=None, *, device="cpu") -> dict:
    # 訓練時計算梯度並更新權重，驗證時使用評估模式
    training = optimizer is not None
    model.train(training)
    total = correct = choices = choice_correct = 0
    raw_illegal = masked_illegal = 0
    loss_sum = 0.0

    with torch.set_grad_enabled(training):
        for batch in loader:
            # 資料集留在主記憶體，每次只把目前批次送到模型所在裝置。
            features = batch["features"].to(device, non_blocking=True)
            mask = batch["action_mask"].to(device, non_blocking=True)
            target = batch["action_index"].to(device, non_blocking=True)
            logits = model(features)

            if not torch.isfinite(logits).all():
                raise ValueError("non-finite logits")

            # 只在當下合法的動作中計算教師答案的交叉熵
            masked = logits.masked_fill(~mask, float("-inf"))
            loss = F.cross_entropy(masked, target)
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")

            if training:
                # 清掉上一批的梯度，再用本批的 loss 反向傳播並更新權重。
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            pred = masked.argmax(dim=1)
            hit = pred == target
            # 另外統計至少有兩種合法動作的決策，避免只能過牌的樣本拉高準確率
            choice = mask.sum(dim=1) > 1

            # 比較遮罩前後的首選動作，分別累計模型原始與實際選擇的非法次數
            raw_pred = logits.argmax(dim=1, keepdim=True)
            raw_illegal += (~mask.gather(1, raw_pred)).sum().item()
            masked_illegal += (~mask.gather(1, pred.unsqueeze(1))).sum().item()

            total += target.numel()
            correct += hit.sum().item()
            choices += choice.sum().item()
            choice_correct += (hit & choice).sum().item()

            # 依批次的實際筆數加權，讓最後一個小批次也按相同比例計入平均
            loss_sum += loss.item() * target.numel()

    if total == 0:
        raise ValueError("empty epoch")

    return {
        "samples": total,
        "loss": loss_sum / total,
        "accuracy": correct / total,
        "choice_samples": choices,
        "choice_accuracy": choice_correct / choices if choices else None,
        "raw_illegal_rate": raw_illegal / total,
        "illegal_rate": masked_illegal / total,
    }


def train_bc(
        dataset: Path,
        runs_dir: Path,
        *,
        epochs: int = 3,
        batch_size: int = 128,
        lr: float = 0.001,
        seed: int = 42,
        version: str = "bc_v1",
        device: str = "auto",
) -> Path:
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")

    target_device = training_device(device)
    gpu = target_device.type == "cuda"
    device_name = torch.cuda.get_device_name(target_device) if gpu else "CPU"
    print(f"訓練裝置：{target_device.type}（{device_name}）", flush=True)

    dataset = Path(dataset).resolve()
    # 依完整對局切分資料，保留測試集供後續評測
    split = split_v1_by_game(DecisionDataset(dataset), seed=seed)
    sizes = {
        "train": len(split.train),
        "val": len(split.val),
        "test": len(split.test),
    }
    print(f"決策筆數 {sizes}，排除的殘局 {split.excluded_game}")

    # 訓練資料用獨立的亂數產生器洗牌，相同種子可以重現批次順序。
    shuffle_rng = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        split.train, batch_size=batch_size, shuffle=True, generator=shuffle_rng, pin_memory=gpu,
    )
    val_loader = DataLoader(split.val, batch_size=batch_size, pin_memory=gpu)

    torch.manual_seed(seed)
    # 依指定版本建立模型，兩個版本沿用相同的資料切分與訓練流程。
    model = build_executor(version).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    config = {
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        "device": target_device.type, "device_name": device_name,
    }
    # 記下資料檔雜湊與切分筆數，日後可核對這組權重的訓練來源
    source = {
        "path": str(dataset),
        "sha256": sha256_file(dataset),
        "schema_version": SCHEMA_VERSION,
        "split_samples": sizes,
        "excluded_game": split.excluded_game,
    }

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="vlog_bc_", dir=runs_dir))
    checkpoint = folder / "last.pt"
    history = []

    for epoch in range(1, epochs + 1):
        train = run_epoch(model, train_loader, optimizer, device=target_device)
        val = run_epoch(model, val_loader, device=target_device)
        history.append({"epoch": epoch, "train": train, "val": val})

        for phase, metrics in (("train", train), ("val", val)):
            accuracy = metrics["choice_accuracy"]
            choice_text = "無樣本" if accuracy is None else f"{accuracy:.2%}"
            print(
                f"epoch {epoch} {phase}  loss={metrics['loss']:.4f}  "
                f"acc={metrics['accuracy']:.2%}  choice_acc={choice_text}  "
                f"raw_illegal={metrics['raw_illegal_rate']:.2%}  "
                f"illegal={metrics['illegal_rate']:.2%}"
            )

        # 先寫完本輪權重與指標，再取代上一輪的 checkpoint
        pending = folder / "last.tmp"
        torch.save({
            "epoch": epoch,
            "config": config,
            "source": source,
            "history": history,
            # 把架構版本與權重一起保存，匯出時才能還原對應的動作頭。
            "model_version": version,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),

        }, pending)
        pending.replace(checkpoint)

    return checkpoint

# 完整寫入後再替換，避免訓練中斷造成存檔損壞
def _save_checkpoint(path: Path, state: dict) -> None:
    pending = path.with_suffix(".tmp")
    try:
        torch.save(state, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _restore_w12(path, split, config, model, optimizer, shuffle, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)

    # 確認續訓使用相同的資料與訓練條件
    if saved.get("source") != split.source:
        raise ValueError("續訓資料不符，請核對組別、分檔雜湊及牌山")

    if saved.get("config") != config or saved.get("model_version") != config["version"]:
        raise ValueError("續訓設定不符，請核對模型、批量及訓練環境")

    history = saved["history"]
    if not history or saved["epoch"] != len(history) or history[-1]["epoch"] != saved["epoch"]:
        raise ValueError("存檔輪次與歷程不符")

    # 還原模型權重與 Adam 最佳化器狀態
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])

    # 還原模型取樣與資料洗牌的亂數狀態
    torch.set_rng_state(saved["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], device)

    shuffle.set_state(saved["shuffle_rng"])
    return history, saved["carry"]


def _train_w12(split, runs_dir, device, epochs, resume):
    config = dict(split.config)
    trial = split.source["group"] == "trial"

    if trial:
        config["updates"] = None

    config["device"] = device.type
    config["device_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    config["torch_version"] = str(torch.__version__)

    print(f"訓練裝置：{device}（{config['device_name']}）", flush=True)

    if config["optimizer"] != "Adam" or config["sampling"] != "shuffle_without_replacement_each_pass":
        raise ValueError("不支援的最佳化器或取樣設定")

    size = config["batch_size"]

    # 模型初始化與資料洗牌使用獨立亂數狀態
    torch.manual_seed(config["seed"])
    shuffle = torch.Generator().manual_seed(config["seed"])
    w13 = split.source["group"] == "10m"

    if w13:
        # 全量資料只洗牌一次，依 W12 的更新次數分段存檔
        interval = config["updates"]
        config["compare_updates"] = interval
        config["updates"] = math.ceil(len(split.train) / size)
        chunks = torch.randperm( len(split.train), generator=shuffle).split(interval * size)
        epochs = len(chunks)

    model = build_executor(config["version"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    history = []
    carry = torch.empty(0, dtype=torch.long)

    # 模型初始化會消耗亂數，完成後才還原上一輪的亂數狀態
    if resume is not None:
        history, carry = _restore_w12(
            resume, split, config, model, optimizer, shuffle, device
        )

    updates = sum(item["updates"] for item in history)
    samples = sum(item["train"]["samples"] for item in history)

    # 正式組依固定更新次數計算需要的訓練輪數
    if not trial and not w13:
        epochs = math.ceil(config["updates"] * size / len(split.train))

    if len(history) >= epochs:
        raise ValueError("已達訓練目標，試訓的 --epochs 代表總輪數")

    runs_dir.mkdir(exist_ok=True, parents=True)
    folder = Path(mkdtemp(
        prefix="w13_10m_" if w13 else f"w12_{split.source['group']}_",
        dir=runs_dir,
    ))
    checkpoint = folder / "last.pt"

    print(
        f"訓練筆數 {len(split.train):,}，"
        f"驗證筆數 {len(split.val):,}，"
        f"起始更新 {updates:,}"
    )
    print(f"存檔位置：{checkpoint.resolve()}", flush=True)

    gpu = device.type == "cuda"
    val_loader = DataLoader(
        split.val, batch_size=size, pin_memory=gpu,
    )

    # W13 的 epoch 代表存檔段次，續訓時從下一段接續原本的洗牌順序
    for epoch in range(len(history) + 1, epochs + 1):
        order = chunks[epoch - 1] if w13 else torch.randperm(len(split.train), generator=shuffle)

        if not trial and not w13:
            # 將不足一個批次的資料接到下一輪
            order = torch.cat((carry, order))
            # 最後一輪只取達到更新目標所需的完整批次
            batches = min(len(order) // size, config["updates"] - updates)
            stop = batches * size
            carry = order[stop:].clone() if epoch < epochs else order.new_empty(0)
            order = order[:stop]

        # 千萬組由取樣器提供整批索引，停用自動分批並保留尾批
        train_loader = DataLoader(
            split.train,
            batch_size=None if w13 else size,
            sampler=order.split(size) if w13 else order.tolist(),
            pin_memory=gpu,
        )

        started = perf_counter()

        # 沿用既有的合法動作遮罩與交叉熵訓練流程
        train = run_epoch(model, train_loader, optimizer, device=device)
        val = run_epoch(model, val_loader, device=device)

        updates += len(train_loader)
        samples += train["samples"]

        history.append({
            "epoch": epoch,
            "updates": len(train_loader),
            "train": train,
            "val": val,
            "order_sha256": sha256(order.numpy().tobytes()).hexdigest(),
            "seconds": perf_counter() - started,
        })

        # 保存下一輪續訓所需的完整狀態
        _save_checkpoint(checkpoint, {
            "model_version": config["version"],
            "epoch": epoch,
            "history": history,
            "config": config,
            "source": split.source,
            "updates": updates,
            "samples": samples,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "shuffle_rng": shuffle.get_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if gpu else None,
            "carry": carry,
        })

        # 保留與 W12 更新次數相同的對照模型
        if w13 and updates == interval:
            copyfile(checkpoint, folder / f"step_{updates}.pt")

        print(
            f"進度 {epoch}/{epochs}｜累計更新 {updates:,} 次｜"
            f"累計讀取 {samples:,} 筆次｜"
            f"訓練 loss {train['loss']:.4f}｜"
            f"驗證 loss {val['loss']:.4f}｜"
            f"驗證正確率 {val['accuracy']:.2%}",
            flush=True,
        )

    # 輸出訓練設定、歷程與權重雜湊
    report = {
        "config": config,
        "source": split.source,
        "history": history,
        "updates": updates,
        "samples": samples,
        "checkpoint_sha256": sha256_file(checkpoint),
        "seconds": sum(h["seconds"] for h in history),
    }

    output = folder / "training_summary.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"訓練報告：{output.resolve()}")
    return checkpoint


def train_w12(
    manifest: Path,
    runs_dir: Path,
    *,
    group: str = "trial",
    epochs: int | None = None,
    resume: Path | None = None,
) -> Path:
    if epochs is not None and (group != "trial" or type(epochs) is not int or epochs < 1):
        raise ValueError("--epochs 僅供試訓使用，必須是正整數")

    if resume is not None and not resume.is_file():
        raise FileNotFoundError(resume)

    # 固定 CUDA 矩陣運算設定，確保續訓結果可重現
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    print(f"{group}｜正在核對分檔與牌山…", flush=True)

    if group == "10m":
        device = training_device("cuda")
        print(f"正在準備訓練資料，指定裝置 {device}", flush=True)
        split = load_w13_split(manifest.parent.parent)
    else:
        split = load_w12_split(manifest, group)
        device = training_device(split.config["device"])

    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        return _train_w12(split, Path(runs_dir), device, epochs or 2, resume)
    finally:
        torch.set_deterministic_debug_mode(previous)


def _w12_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="W12 分檔 BC 訓練")
    parser.add_argument("group", nargs="?", choices=("trial", "100k", "1m"), default="trial")
    parser.add_argument("--manifest", type=Path, default=W12_MANIFEST)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS / "W12")
    parser.add_argument("--epochs", type=int, help="試訓預期完成的總輪數")
    parser.add_argument("--resume", type=Path, help="上次訓練的 last.pt")
    args = parser.parse_args(argv)

    path = train_w12(
        args.manifest,
        args.runs_dir,
        group=args.group,
        epochs=args.epochs,
        resume=args.resume,
    )
    print(f"訓練結果已保存：{path.resolve()}")


def main() -> None:
    if sys.argv[1:2] == ["w13"]:
        parser = argparse.ArgumentParser(description="W13 千萬組 BC 訓練")
        parser.add_argument("group", choices=["10m"])
        parser.add_argument("--resume", type=Path)
        args = parser.parse_args(sys.argv[2:])

        train_w12(
            W12_MANIFEST,
            DEFAULT_RUNS / "W13",
            group=args.group,
            resume=args.resume,
        )
        return

    if sys.argv[1:2] == ["w12"]:
        _w12_main(sys.argv[2:])
        return
    
    parser = argparse.ArgumentParser(description="台麻 VLOG 行為複製訓練")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", choices=("bc_v1", "bc_v2"), default="bc_v1")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if not args.dataset.is_file():
        parser.error(f"找不到資料集 {args.dataset}，請用 --dataset 指定 W8 決策 JSONL")

    checkpoint = train_bc(
        args.dataset, args.runs_dir, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, version=args.version, device=args.device,
    )
    print(f"訓練結果已保存：{checkpoint.resolve()}")


if __name__ == "__main__":
    main()
