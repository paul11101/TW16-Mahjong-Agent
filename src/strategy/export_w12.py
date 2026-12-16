import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from src.control.model_adapter import build_policy
from src.control.model_verify import parse_case, verify_policy
from src.control.release import sha256_file
from src.control.util import atomic_write_json
from .action_mask import ACTION_SPACE_SIZE, action_to_index
from .convert_batch import W11_TEACHER
from .encoder import encode_observation
from .train_ddqn import QNetwork
from .training_sample import SCHEMA_VERSION
from .vlog_executor import build_executor


def load_weights(path, digest, device):
    # 確認權重與原始訓練紀錄一致
    if sha256_file(path) != digest:
        raise ValueError(f"訓練權重雜湊不符：{path}")

    return torch.load(path, map_location=device, weights_only=True)


def best_legal(scores, actions):
    # 同分時保留合法清單中較早的動作
    return max(actions, key=lambda a: scores[action_to_index(a)])


@torch.no_grad()
def export_model(model, path, cases, device, *, is_q=False):
    if not cases:
        raise ValueError("缺少驗證牌例")

    model.to(device).eval()
    torch.jit.script(model).save(str(path))

    # 沿用整合端的模型載入方式
    policy = build_policy("model", checkpoint=path, device=str(device))
    expected_cases, max_error = [], 0.0

    for case in cases:
        x = torch.tensor(
            [encode_observation(case.observation)],
            device=device, dtype=torch.float32,
        )

        before = model(x)
        after = policy.backend.model(x)

        if (after.shape != (1, ACTION_SPACE_SIZE)
                or after.dtype != torch.float32
                or not torch.isfinite(after).all()):
            raise ValueError(f"{path.name} 輸出格式或數值錯誤")

        # 比對匯出前後全部動作分數
        torch.testing.assert_close(after, before)
        max_error = max(max_error, (after - before).abs().max().item())

        best = best_legal(before[0].tolist(), case.legal_actions)

        # Q 模型以匯出前的合法動作最高分作為驗證答案
        if is_q:
            case = replace(case, expected_action_id=best.id)
        elif best.id != case.expected_action_id:
            raise ValueError(f"{path.name} 原模型動作不符：{case.name}")

        expected_cases.append(case)

    # 驗證合法性、重複推論一致性及代打次數
    check = verify_policy(policy, expected_cases)
    if not check.ok:
        raise ValueError("；".join(check.problems))

    print(f"{path.name}｜{len(cases)} 手驗證通過｜最大誤差 {max_error:.8g}")

    return {
        "file": path.name,
        "model_sha256": policy.checkpoint_sha256,
        "output_type": "raw_q_values" if is_q else "raw_logits",
        "max_abs_error": max_error,
        "fallback_decisions": check.fallbacks,
        "cases": [asdict(row) for row in check.cases],
    }


def read_bc(group, folder, archive, seeds, device):
    name = f"w12_bc_{group}"
    data = json.loads(archive.read(f"{name}_expected_actions.json"))
    digest = data["source_checkpoint_sha256"]

    saved = load_weights(folder / "last.pt", digest, device)
    src, cfg = saved["source"], saved["config"]
    walls = src["wall_seeds"]
    cases = [parse_case(row, i) for i, row in enumerate(data["cases"])]
    minimum = {"100k": 100_000, "1m": 1_000_000}[group]

    # 確認教師版本、資料規模及訓練進度
    if (data["model_version"] != name or src["group"] != group
            or src["teacher"] != W11_TEACHER
            or src["schema_version"] != SCHEMA_VERSION
            or saved["model_version"] != "bc_v2"
            or len(cases) != 12
            or src["split_samples"]["train"] < minimum
            or saved["updates"] != cfg["updates"]
            or saved["samples"] != saved["updates"] * cfg["batch_size"]):
        raise ValueError(f"{group} 版本、資料量或訓練進度不符")

    # 對戰牌山必須與原始資料集分開
    if any(set(seeds).intersection(part) for part in walls.values()):
        raise ValueError(f"{group} 評測牌山與資料集重疊")

    model = build_executor(saved["model_version"]).to(device)
    model.load_state_dict(saved["model_state_dict"])

    info = {
        "source_sha256": digest,
        "samples": src["split_samples"],
        "updates": saved["updates"],
        "reads": saved["samples"],
    }

    settings = (cfg, src["shards"], walls["val"], walls["test"])
    return model, cases, info, settings


def export_w12(bc_dirs, q_dir, samples, output, seeds, device):
    models, reference = {}, None
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as tmp, ZipFile(samples) as archive:
        stage = Path(tmp) / "release"
        stage.mkdir()

        for group in ("100k", "1m"):
            model, cases, info, settings = read_bc(
                group, bc_dirs[group], archive, seeds, device,
            )

            # 兩組共用訓練設定、保留牌山及驗證牌例
            key = (settings, [(c.observation, c.legal_actions) for c in cases])
            if reference is not None and key != reference:
                raise ValueError("兩組訓練條件、保留牌山或驗證牌例不同")

            reference = key
            path = stage / f"w12_bc_{group}.pt"
            models[group] = info | export_model(model, path, cases, device)

        # 只載入同一次 DDQN 實驗登記的權重
        q = json.loads((q_dir / "summary.json").read_text(encoding="utf-8"))
        groups = q["groups"]

        if ("mixed" in groups) != (q["real_available"] > 0):
            raise ValueError("混合組與真人訓練筆數不符")

        for group in ("sim", "mixed"):
            if group == "mixed" and group not in groups:
                continue

            item = groups[group]
            saved = load_weights(q_dir / f"{group}.pt", item["sha256"], device)

            if (saved["history"] != item["history"]
                    or len(saved["history"]) != q["updates"]
                    or item["real_per_batch"] != (8 if group == "mixed" else 0)):
                raise ValueError(f"{group} 訓練紀錄不符")

            model = QNetwork().to(device)
            model.load_state_dict(saved["online"])

            path = stage / f"w12_ddqn_{group}.pt"
            models[group] = export_model(model, path, cases, device, is_q=True)
            models[group]["source_sha256"] = item["sha256"]
            models[group]["real_per_batch"] = item["real_per_batch"]

        report = {
            "models": models,
            "torch_version": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(device),
            "bc_config": settings[0],
            "samples_sha256": sha256_file(samples),
            "base_sha256": q["base_sha256"],
            "real_available": q["real_available"],
            "mixed": "已驗證" if "mixed" in models else "未完成，缺合格真人經驗",
        }

        # 全部模型驗證通過後才發布正式目錄
        atomic_write_json(stage / "manifest.json", report)
        stage.rename(output)

    return report