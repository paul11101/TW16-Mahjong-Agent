import json
import sys
from itertools import takewhile

import pytest
import torch

from src.control.release import sha256_file
from src.strategy import export_vlog_bc as exporter
from src.strategy.dataset_builder import write_dataset
from src.strategy.export_vlog_bc import export_bc
from src.strategy.generate_dataset import generate_records
from src.strategy.train_vlog_bc import train_bc
from src.strategy.training_sample import SCHEMA_VERSION
from src.strategy.vlog_executor import VlogBCExecutor, build_executor


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    # 用四個完整對局訓練一輪，取得可供匯出比對的權重。
    folder = tmp_path_factory.mktemp("bc_export")
    data = folder / "decisions.jsonl"
    records = takewhile(lambda row: row.wall_seed < 104, generate_records(start_seed=100))
    write_dataset(records, data)
    return train_bc(data, folder / "runs", epochs=1, batch_size=32)


def test_release_matches_day4(checkpoint, tmp_path):
    destination = tmp_path / "bc_v1"
    model_file = export_bc(checkpoint, destination)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    report = json.loads((destination / "training.json").read_text(encoding="utf-8"))

    assert model_file.name == report["model"] == "bc_v1.pt"
    assert report["model_sha256"] == sha256_file(model_file)
    for key in ("epoch", "config", "source", "history"):
        assert report[key] == saved[key]

    # 核對訓練權重與匯出模型對同一批牌面給出的動作分數。
    original = VlogBCExecutor().eval()
    original.load_state_dict(saved["model_state_dict"])
    deployed = torch.jit.load(str(model_file), map_location="cpu").eval()
    with torch.inference_mode():
        features = torch.zeros(2, 555, dtype=torch.float32)
        logits = deployed(features)
        assert logits.shape == (2, 125) and logits.dtype == torch.float32
        torch.testing.assert_close(logits, original(features))

    with pytest.raises(FileExistsError):
        export_bc(checkpoint, destination)


def test_wrong_schema_leaves_no_release(checkpoint, tmp_path):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # 模擬不相容的資料格式，確認匯出失敗後沒有留下發布目錄。
    saved["source"]["schema_version"] = "unknown"
    bad = tmp_path / "bad.pt"
    torch.save(saved, bad)

    destination = tmp_path / "bc_v1"
    with pytest.raises(ValueError, match="schema"):
        export_bc(bad, destination)
    assert not destination.exists()


def test_cli_exports_nested_v2_and_explicit_legacy_v1(tmp_path, monkeypatch):
    # 兩份權重同時存在時，預設匯出 v2；指定舊路徑仍可匯出 v1。
    legacy = tmp_path / "vlog_bc_old" / "last.pt"
    new = tmp_path / "bc_v2_runs" / "vlog_bc_new" / "last.pt"
    for path, version in ((legacy, "bc_v1"), (new, "bc_v2")):
        path.parent.mkdir(parents=True)
        saved = {
            "source": {"schema_version": SCHEMA_VERSION}, "epoch": 1,
            "history": [{"epoch": 1}], "config": {},
            "model_state_dict": build_executor(version).state_dict(),
        }
        if version == "bc_v2":
            saved["model_version"] = version
        torch.save(saved, path)

    monkeypatch.setattr(exporter, "DEFAULT_RUNS", tmp_path)
    for version, args in (("bc_v2", []), ("bc_v1", ["--checkpoint", str(legacy)])):
        monkeypatch.setattr(sys, "argv", ["export_vlog_bc", *args])
        exporter.main()
        release = tmp_path / version
        report = json.loads((release / "training.json").read_text(encoding="utf-8"))
        assert report["model_version"] == version
        assert report["model_sha256"] == sha256_file(release / f"{version}.pt")


def test_cli_reports_multiple_v2_runs(tmp_path, monkeypatch, capsys):
    # 同時找到兩份 v2 權重時，錯誤訊息應列出兩條路徑供使用者選擇。
    for name in ("vlog_bc_one", "vlog_bc_two"):
        run = tmp_path / "bc_v2_runs" / name
        run.mkdir(parents=True)
        torch.save({"model_version": "bc_v2"}, run / "last.pt")

    monkeypatch.setattr(exporter, "DEFAULT_RUNS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["export_vlog_bc"])
    with pytest.raises(SystemExit) as error:
        exporter.main()
    message = capsys.readouterr().err
    assert error.value.code == 2 and "--checkpoint" in message
    assert "vlog_bc_one" in message and "vlog_bc_two" in message
