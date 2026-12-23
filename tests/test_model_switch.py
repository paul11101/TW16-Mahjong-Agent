"""離線檢查切版防錯，不啟動瀏覽器。"""
import json
from pathlib import Path
import pytest

if Path(__file__).with_name("run_model_switch.py").exists():
    import run_model_switch as switch
else:
    from test_interface import run_model_switch as switch


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """建立微型交付資料，獨立測試錯版及毀損。"""
    monkeypatch.chdir(tmp_path)
    inputs = Path("inputs.json")
    inputs.write_bytes(b"[]")
    manifest = dict(inputs=str(inputs), inputs_sha256=switch.sha256_file(inputs))
    for group in switch.ORDER[:2]:
        source = Path("models") / group
        target = tmp_path / "deploy" / group
        source.mkdir(parents=True)
        target.mkdir(parents=True)
        raw, artifact = source / "last.pt", target / "bc_v2.pt"
        raw.write_text(group)
        artifact.write_text(group + "jit")
        spec = dict(source=switch.sha256_file(raw), deploy=switch.sha256_file(artifact), train=10)
        manifest[group] = spec
        data = dict(source=dict(group=group, split_samples=dict(train=10)), config={})
        (source / "training_summary.json").write_text(json.dumps(dict(data, checkpoint_sha256=spec["source"])))
        (target / "training.json").write_text(json.dumps(dict(data, model_sha256=spec["deploy"], model_version="bc_v2")))
    (tmp_path / "model_manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_valid(bundle):
    """完整交付可通過。"""
    assert switch.validate(bundle)["100k"]["train"] == 10


@pytest.mark.parametrize("name", ["inputs.json", "models/100k/last.pt", "deploy/1m/bc_v2.pt"])
def test_corrupt(bundle, name):
    """錯樣本或權重在載入前攔截。"""
    (bundle / name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA256"):
        switch.validate(bundle)


def test_missing(tmp_path):
    """缺檔不允許繼續。"""
    with pytest.raises(FileNotFoundError):
        switch.check_hash(tmp_path / "absent.pt", "a"*64)


def test_group(bundle):
    """兩版同名仍須檢查來源組別。"""
    path = bundle / "models/1m/training_summary.json"
    data = json.loads(path.read_text())
    data["source"]["group"] = "100k"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metadata"):
        switch.validate(bundle)


def test_rollback():
    """切版失敗及切回後分數改變均須阻止通過。"""
    a = dict(group="100k", deploy="a", cases=[dict(original="discard_1", logits_sha256="x")])
    b = dict(a, group="1m", deploy="b")
    assert switch.compare([a, b, a]) == 0
    with pytest.raises(ValueError, match="switch"):
        switch.compare([a, a, a])
    with pytest.raises(ValueError, match="rollback"):
        switch.compare([a, b, dict(a, cases=[dict(original="discard_1", logits_sha256="y")])])
