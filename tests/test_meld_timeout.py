"""離線檢查吃碰重拍、診斷及真人經驗對齊。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.game_runner import PHASE_REACTION, Snapshot
from src.control.model_adapter import ModelPolicy
from src.control.real_round import RoundRecorder
from src.control.step_trace import StepTracer
from src.control.vision_adapter import DetectorVision
from src.control.vision_melds import ExpectedMeld, MeldVerifier
from src.perception.verifier import MultiFrameVerifier
from src.strategy.action_mask import CHI_OFFSET, WIN_INDEX
from src.strategy.experience import read_round
from tests.test_vision_melds import PONG_HAND, reaction_state
from tests.test_vision_turns import build, state


BEFORE = reaction_state(PONG_HAND, 33, 2, "btn_peng")
HAND = list(PONG_HAND)
HAND.remove(33)
HAND.remove(33)


def test_new_pass_candidate_recorded(tmp_path, monkeypatch):
    """初拍只有碰，重拍出現過，兩份紀錄都須保留最後兩個選項。"""
    initial = {**BEFORE, "action_buttons": BEFORE["action_buttons"][:1]}
    backend = SimpleNamespace(predict=lambda features, mask: [
        float(CHI_OFFSET <= i < WIN_INDEX) for i in range(len(mask))
    ])
    policy = ModelPolicy(backend, model_version="offline_test")
    recorder = RoundRecorder(policy, tmp_path, "g", "T1")
    tracer = StepTracer(recorder.trace, "g", venue="real_table", policy=recorder)
    tracer.write_header(strategy_version=policy.strategy_version)
    _, mouse, _, turns = build([BEFORE, state(HAND), state(HAND)], own_melds=[],
                               policy=recorder, record_round=True)
    run = recorder.wrap(tracer.wrap(turns[PHASE_REACTION]))
    result = run(Snapshot(phase=PHASE_REACTION, fingerprint="start", data=initial))
    assert result.success and len(mouse.clicks) == 1
    assert result.decision is recorder.calls[-1][0]
    assert {a["id"] for a in recorder.steps[0]["legal_actions"]} == {"pong_33", "pass"}
    monkeypatch.setattr("src.control.real_round.ask_score", lambda: 0)
    recorder.finish(SimpleNamespace(finished=True, reason="game_over", steps=1))
    assert len(read_round(recorder.output)[1]) == 1


@pytest.mark.parametrize("change", [False, True])
def test_drop_rechecked_on_fresh_frame(change):
    """第一次驟降後仍需新畫面，按鈕區有變時重新辨識。"""
    history = MultiFrameVerifier()
    history.update(BEFORE["hand_cards"])
    history.update(BEFORE["hand_cards"])
    calls = []

    def detect(image, **kwargs):
        """模擬第二幀進入結算。"""
        calls.append(1)
        data = state(HAND, over=bool(image[46, 365, 0]))
        cards = data["hand_cards"]
        return dict(data, verification=history.update(cards), validity=history.validate_state(cards))

    vision = DetectorVision(SimpleNamespace(base_height=100, detect_full_state=detect, verifier=history))
    first = np.zeros((100, 400, 3), np.uint8)
    second = first.copy()
    second[46, 365, 0] = int(change)
    controller = SimpleNamespace(is_running=True, capture=iter([first, second]).__next__)
    verifier = MeldVerifier(ExpectedMeld(None, tuple(HAND)), controller, vision, (400, 100), 1,
                            min_confidence=.6, attempts=2, poll_interval=0, sleep=lambda _: None,
                            clock=lambda: 0, foreground_check=None, base_verifier=None)
    result = verifier.wait()
    assert result.polls == 2 and result.verified == (not change)
    assert len(calls) == 1 + int(change)
    assert list(history.history)[-1] == list(history.history)[-2]


def test_extra_missing_tile_only_diagnosed(tmp_path):
    """多缺一張且有低信心時，留下證據、鎖住後續點擊。"""
    events = []
    logger = SimpleNamespace(log_event=lambda event, **kw: events.append(event.payload))
    melds = []
    _, mouse, _, turns = build([BEFORE, state(HAND[:-1], low=(0,))], own_melds=melds,
                               debug_dir=str(tmp_path), logger=logger)
    snap = Snapshot(phase=PHASE_REACTION, fingerprint="start", data=BEFORE)
    result = turns[PHASE_REACTION](snap)
    assert result.error == "ACTION_TIMEOUT" and not result.receipt.state_verified
    assert not turns[PHASE_REACTION](snap).success
    assert not melds and len(mouse.clicks) == 1
    polls = [event for event in events if event.get("kind") == "vision_meld_poll"]
    assert len(polls) == 6
    assert polls[-1]["possible_discard_tile"] == HAND[-1]
    assert polls[-1]["low_tiles"] == [HAND[0]]
    assert all(row["capture_ms"] >= 0 and row["detect_ms"] >= 0 for row in polls)
    assert len(list(tmp_path.glob("*_meld_*_poll_*.png"))) == 6

