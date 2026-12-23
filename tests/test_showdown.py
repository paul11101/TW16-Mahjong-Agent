"""W13 第十三批第 3 局，穩定但張數不足的攤牌過場。"""
import numpy as np
import pytest

from src.perception.verifier import MultiFrameVerifier
from test_interface.run_real_loop import wait_for_settlement
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_discard_check import seen
from tests.test_retry import FakeVerifier, ok
from tests.test_vision_turns import build


@pytest.mark.parametrize("case", ["end", "draw", "single", "timeout", "focus", "pause", "late",
                                  "turn", "button", "wrong", "recover", "near", "animation"])
def test_short_showdown(case):
    """以真實多幀驗證器重播 16、11、4、8、8，結算與動作結果分開核對。"""
    hand = [0, 0, 19, 20, 23, 24, 26, 12, 13, 14, 14, 16, 16, 28, 29, 29, 32]
    waiting = hand.copy()
    waiting.remove(12)
    last = waiting[:8]
    if case == "recover":
        last = waiting
    if case == "wrong":
        last = hand[1:]
    if case == "near":
        last = waiting[:15]
    hands = [hand, waiting, waiting[:11], waiting[:4], last, last]
    runner, mouse, detector, _ = build([], confirm=False, policy=ScriptedPolicy("discard_12"),
                                       verifier=FakeVerifier([ok()]), verify_discard=True, defer_discard=True)
    runner.max_steps = 1
    runner.advance_timeout = 4
    observer = runner.observe_fn.__self__
    observer.vision.hand_reuse = True
    observer.capture_fn = iter([np.full((100, 400, 3), i, np.uint8) for i in range(6)]).__next__
    detector.verifier = MultiFrameVerifier()
    detector.verifier.update(seen(hand)["hand_cards"])

    def detect(image, **kwargs):
        """只替換模板辨識輸出，保留張數驗證、重拍與過場判斷。"""
        i = int(image[0, 0, 0])
        state = seen(hands[i], turn=i == 0 or (i == 5 and case == "turn"))
        if i == 5 and case == "button":
            state["action_buttons"] = [dict(name="btn_pass", bbox=(300, 40, 30, 20), confidence=.99)]
        if i == 5 and case == "animation":
            state["is_animating"] = True
        cards = state["hand_cards"]
        state["verification"] = detector.verifier.update(cards)
        state["validity"] = detector.verifier.validate_state(cards)
        return state

    detector.detect_full_state = detect
    calls, budgets = [], []

    def controls(image):
        """模擬攤牌後延遲出現的結算、流局或缺乏終局證據。"""
        calls.append(1)
        return dict(in_settlement=(case == "end" and len(calls) >= 3)
                    or (case == "single" and len(calls) == 1),
                    active_animations=["anim_round_draw"] if case == "draw" else [])

    detector.detect_controls = controls

    def probe(budget):
        """補查沿用原期限，不得跨過暫停或失焦。"""
        budgets.append(budget)
        if case == "pause":
            runner.controller.pause()
            runner.controller.resume()
            return True
        if case == "late":
            runner._sleep(budget + .1)
            return True
        return wait_for_settlement(runner.controller, observer.vision, lambda: case != "focus",
                                   (100, 400), lambda *a, **k: None, timeout=budget,
                                   clock=runner._clock, sleep=runner._sleep) is not None

    runner.discard_end_probe = probe
    runner.game_over_probe = lambda: False
    summary = runner.run()
    step, = runner.records
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    if case == "near":
        # 15 張屬不可用快照，原有五幀連續失敗分支也會查結算，未取得證據仍須暫停。
        assert len(budgets) == 1 and not summary.finished and summary.interventions == 1
        assert step.detail["frame_checks"][-1]["reason"] == "invalid"
        assert step.error == "DISCARD_UNCONFIRMED" and not step.success
        return
    if case in ("turn", "button", "wrong", "recover", "animation"):
        assert not budgets and step.success == (case == "recover")
        return
    checks = step.detail["frame_checks"]
    assert [c["count"] for c in checks] == [16, 11, 4, 8, 8]
    assert checks[-1]["reason"] == "observed" and checks[-1]["stable"]
    assert len(budgets) == 1 and 0 < budgets[0] < 4
    assert step.error == "DISCARD_UNCONFIRMED" and not step.success and not step.state_verified
    assert summary.failed == 1 and summary.completed == 0
    assert summary.finished == (case in ("end", "draw"))
    assert summary.interventions == int(not summary.finished)
    if case == "end":
        assert len(calls) == 4
