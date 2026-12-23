import json

import pytest
import torch

from src.rules.rule import RULESET_VERSION
from src.strategy import experience as exp
from src.strategy.train_ddqn import QNetwork


# 只在 pytest 暫存目錄建立合成紀錄
def write_game(folder, game_id="g1", table="T1", delta=-100, **change):
    obs = {
        "seat": 0, "current_player": 0, "hand": list(range(17)),
        "discards": [[], [], [], []],
        "melds": [[], [], [], []],
        "flowers": [[], [], [], []],
    }
    actions = [{"id": f"d{i}", "action": "discard", "tile": i} for i in range(2)]

    game = {
        "game_id": game_id,
        "table_id": table,
        "seat": 0,
        "rule_version": RULESET_VERSION,
        "completed": True,
        "score_delta": delta,
        "steps": [
            {"step": i, "observation": obs, "legal_actions": actions}
            for i in range(2)
        ],
    }

    path = folder / f"{game_id}.round.json"
    path.write_text(json.dumps(game), encoding="utf-8")
    common = {"venue": "real_table", "game_id": game_id}
    trace = [dict(common, type="header", strategy_version="model_test")]

    for i in range(2):
        trace.append(dict(
            common, type="step", step=i, success=True, state_verified=True,
            ui_action_executed=True, skipped=False, fallback=False, override=None,
            executed_action_id=f"d{i}",
            suggestion={
                "action_id": f"d{i}", "reason": "model test: ok",
                "score": 0.8, "candidates": actions,
            },
        ))

    trace[-1].update(change)
    (folder / f"{game_id}.trace.jsonl").write_text(
        "\n".join(map(json.dumps, trace)), encoding="utf-8",
    )
    return path


# 同桌切分並確認終局分差只計算一次
def test_table_split_and_terminal_reward(tmp_path):
    write_game(tmp_path)
    write_game(tmp_path, "g2", "T2")
    real, audit = exp.collect_real(tmp_path, {"T1"})

    assert audit["held_out"] == {"g2": "T2"}
    assert [s.reward for s in real] == [0, -100]
    assert real[0].next_observation == real[1].record.observation
    assert real[1].done and real[1].record.decision.action.id == "d1"


# 任一步出現代打、改選或操作異常，整局不得納入
@pytest.mark.parametrize("bad", [
    {"fallback": True},
    {"override": {"action_id": "d0"}},
    {"executed_action_id": "d0"},
    {"state_verified": False},
    {"venue": "custom_page"},
    {"step": 3},
])
def test_bad_step_excludes_whole_game(tmp_path, bad):
    write_game(tmp_path, **bad)
    real, audit = exp.collect_real(tmp_path, {"T1"})
    assert not real and "g1" in audit["rejected"]


# 缺少必要欄位的真人牌局必須排除
@pytest.mark.parametrize("key", ["score_delta", "observation", "legal_actions"])
def test_missing_fields(tmp_path, key):
    path = write_game(tmp_path)
    game = json.loads(path.read_text(encoding="utf-8"))
    obj = game if key == "score_delta" else game["steps"][0]
    del obj[key]
    path.write_text(json.dumps(game), encoding="utf-8")

    assert not exp.collect_real(tmp_path, {"T1"})[0]


# 兩組使用相同模擬樣本，僅替換指定比例的真人經驗
def test_paired_batches(tmp_path):
    _, sim = exp.read_round(write_game(tmp_path, "sim"))
    _, real = exp.read_round(write_game(tmp_path, "real", delta=100))
    pure = exp.make_batches(sim, [])
    groups = exp.make_batches(sim, real)

    assert set(pure) == {"sim"}
    assert groups["sim"] == pure["sim"]
    assert len(groups["mixed"]) == exp.UPDATES

    for a, b in zip(groups["sim"], groups["mixed"], strict=True):
        assert len(a) == len(b) == 64
        assert a[:56] == b[:56]
        assert all(s.record.game_id == "real" for s in b[56:])


# 確認 GPU 更新權重時不會改動原始模型
@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_cuda_update_keeps_v0(tmp_path):
    _, steps = exp.read_round(write_game(tmp_path))
    device = exp.training_device("cuda")
    base = QNetwork().to(device).eval()
    before = base.q_head.bias.detach().clone()

    saved = exp.fit(base, [steps * 32], device)

    assert saved["online"]["q_head.bias"].is_cuda
    assert torch.equal(before, base.q_head.bias)
    assert not torch.equal(before, saved["online"]["q_head.bias"])