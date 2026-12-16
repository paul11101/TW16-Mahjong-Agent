from pathlib import Path

import pytest
import torch

from src.control import model_adapter
from src.control.model_verify import SampleCase
from src.rules.rule import RulesetConfig
from src.strategy.action_mask import build_action_mask
from src.strategy.evaluation_plan import build_evaluation_games, make_table_policies
from src.strategy.export_w12 import export_model
from src.strategy.run_model_evaluation import compare_scores, evaluate_group
from src.strategy.self_play import record_round
from src.strategy.train_ddqn import QNetwork


# 相同牌局可依設定配對，缺少座位時不能計算正式差距
def test_pairing_requires_the_same_seats():
    games = build_evaluation_games((0,))
    small = dict.fromkeys(games, 100)
    large = dict.fromkeys(reversed(games), 130)

    assert compare_scores(games, small, large)["mean_delta_1m_minus_100k"] == 30

    del large[games[1]]
    report = compare_scores(games, small, large)

    assert report["missing_pairs"] == 1
    assert report["mean_delta_1m_minus_100k"] is None


# 發生代打的牌局不能列入純模型成績
def test_fallback_excludes_whole_game(monkeypatch):
    class BrokenBackend:
        def __init__(self, path, device):
            pass

        def predict(self, features, mask):
            raise RuntimeError("推論失敗")

    monkeypatch.setattr(model_adapter, "TorchScriptBackend", BrokenBackend)

    games = build_evaluation_games((0,))[:1]
    run, scores = evaluate_group(Path("test.pt"), games, RulesetConfig(), "cuda")

    assert run["completed"] == run["fallback_games"] == 1
    assert run["fallback_decisions"] > 0
    assert not scores and run["pure_mean_score"] is None


# 驗證 CUDA 匯出後的 Q 值與合法動作選擇
@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_q_export_uses_legal_actions(tmp_path):
    game = build_evaluation_games((0,))[0]
    _, rows = record_round(game, make_table_policies(game, "random"))
    row = next(r for r in rows if len(r.legal_actions) > 1)

    case = SampleCase(
        "合法動作", row.observation,
        row.legal_actions, row.decision.action.id,
    )
    model = QNetwork().cuda()

    # 非法動作分數最高，合法動作同分時仍取清單第一項
    with torch.no_grad():
        model.q_head.weight.zero_()
        model.q_head.bias.zero_()
        model.q_head.bias[build_action_mask(row.legal_actions).index(0)] = 100

    info = export_model(model, tmp_path / "q.pt", [case], "cuda", is_q=True)

    assert info["cases"][0]["chosen"] == row.legal_actions[0].id
    assert info["fallback_decisions"] == 0
    assert info["max_abs_error"] == 0