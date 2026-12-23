"""W12 兩版 BC 離線切換。從專案根目錄執行，每次載入都使用新程序。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from src.control.release import sha256_file

ORDER = ("100k", "1m", "100k")


def read(path):
    """讀取交付資料或測試報告。"""
    return Path(path).read_text(encoding="utf-8")


def check_hash(path, expected):
    """完整雜湊一致才允許載入。"""
    if sha256_file(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def validate(bundle):
    """確認組別、訓練筆數、樣本來源及兩種權重的對應關係。"""
    manifest = json.loads(read(bundle / "model_manifest.json"))
    check_hash(manifest["inputs"], manifest["inputs_sha256"])
    for key in ("source", "deploy"):
        if manifest["100k"][key] == manifest["1m"][key]:
            raise ValueError(f"duplicate {key}")
    for group in ("100k", "1m"):
        spec = manifest[group]
        source = Path("models") / group
        target = bundle / "deploy" / group
        check_hash(source / "last.pt", spec["source"])
        check_hash(target / "bc_v2.pt", spec["deploy"])
        summary = json.loads(read(source / "training_summary.json"))
        report = json.loads(read(target / "training.json"))
        if (summary["checkpoint_sha256"] != spec["source"]
                or summary["source"]["group"] != group
                or summary["source"]["split_samples"]["train"] != spec["train"]
                or report["model_sha256"] != spec["deploy"]
                or report["model_version"] != "bc_v2"
                or report["source"] != summary["source"]
                or report["config"] != summary["config"]):
            raise ValueError(f"metadata mismatch: {group}")
    return manifest


def verify(bundle, group):
    """舊版樣本只借用觀察與合法選項，以本組原始模型獨立計算預期動作。"""
    import torch
    from src.control.model_adapter import build_policy
    from src.control.model_verify import load_cases
    from src.strategy.action_mask import action_to_index
    from src.strategy.encoder import encode_observation
    from src.strategy.vlog_executor import build_executor

    manifest = validate(bundle)
    spec = manifest[group]
    state = torch.load(Path("models") / group / "last.pt", map_location="cpu", weights_only=True)
    if state["model_version"] != "bc_v2" or state["source"]["group"] != group:
        raise ValueError("wrong checkpoint group")
    original = build_executor("bc_v2")
    original.load_state_dict(state["model_state_dict"], strict=True)
    original.eval()
    results = []
    # Windows 上 TorchScript 的檔名介面可能無法開啟中文絕對路徑。
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        copy = Path(tmp) / "bc_v2.pt"
        shutil.copyfile(bundle / "deploy" / group / copy.name, copy)
        check_hash(copy, spec["deploy"])
        policy = build_policy("model", checkpoint=copy, model_version=f"bc_v2_{group}")
        for case in load_cases(manifest["inputs"]):
            obs, actions = case.observation, case.legal_actions
            x = torch.tensor([encode_observation(obs)], dtype=torch.float32)
            ref, out = original(x), policy.backend.model(x)
            if (x.shape != (1, 555) or out.shape != (1, 125)
                    or out.dtype != torch.float32 or not torch.isfinite(out).all()):
                raise ValueError(f"invalid tensors: {case.name}")
            torch.testing.assert_close(out, ref)
            expected = max(actions, key=lambda a: ref[0, action_to_index(a)].item()).id
            picks = [policy.decide(obs, actions).action.id for _ in range(2)]
            if picks != [expected, expected] or policy.fallback_decisions:
                raise ValueError(f"{case.name}: {expected} vs {picks}, {policy.fallback_reasons}")
            results.append(dict(name=case.name, seat=obs.seat, original=expected, selected=picks,
                                logits_sha256=hashlib.sha256(out.numpy().tobytes()).hexdigest(),
                                max_error=(out-ref).abs().max().item()))
    return dict(group=group, source=spec["source"], deploy=policy.checkpoint_sha256,
                train=spec["train"], fallbacks=policy.fallback_decisions, cases=results)


def compare(runs):
    """驗證 A → B → A 實載版本及切回後的全部結果。"""
    if tuple(run["group"] for run in runs) != ORDER or runs[0]["deploy"] == runs[1]["deploy"]:
        raise ValueError("incorrect switch")
    if runs[0] != runs[2]:
        raise ValueError("rollback mismatch")
    return sum(a["original"] != b["original"] for a, b in
               zip(runs[0]["cases"], runs[1]["cases"], strict=True))


def main():
    """依序啟動三個程序，失敗時以非零碼停止，不覆蓋舊報告。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=ORDER[:2], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.group:
        result = verify(args.bundle, args.group)
    else:
        manifest = validate(args.bundle)
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, group in enumerate(ORDER):
                path = Path(tmp) / f"{i}.json"
                subprocess.run([sys.executable, "-B", __file__, "--bundle", str(args.bundle),
                                "--group", group, "--out", str(path)], check=True)
                runs.append(json.loads(read(path)))
        changed = sum(a["logits_sha256"] != b["logits_sha256"] for a, b in
                      zip(runs[0]["cases"], runs[1]["cases"], strict=True))
        result = dict(inputs_sha256=manifest["inputs_sha256"], reference="original checkpoint",
                      different_logits=changed,
                      different_actions=compare(runs), rollback_ok=True, runs=runs)
        print("A/B/A OK:", len(runs[0]["cases"]), "cases per run,", result["different_actions"], "different")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
