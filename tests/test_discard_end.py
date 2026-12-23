"""W13 第七批，出牌時遇到疑似攤牌的唯讀終局核對。"""
import numpy as np
import pytest

from src.perception.verifier import MultiFrameVerifier
from test_interface.run_real_loop import wait_for_settlement
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_discard_check import seen
from tests.test_retry import FakeVerifier, ok
from tests.test_vision_turns import build


CASES = ("end", "draw", "one", "animation", "empty", "late", "interrupt", "focus",
         "error", "recovered", "wrong")


@pytest.mark.parametrize("case,restored_count", [
    *((case, restored) for case in CASES for restored in (False, True)),
    ("turn", True), ("buttons", True),
])
def test_discard_transition(case, restored_count):
    """重現第七批及第十四批的辨識張數。終局證據絕不回填出牌成功。"""
    hand = [18, 23, 23, 24, 25, 26, 26, 10, 13, 13, 15, 16, 28, 29, 30, 32, 31]
    good = [tile for tile in hand if tile != 10]
    # 第十四批最後一幀恢復張數，歷史仍不足以確認牌面。
    drop = [good[:7], good[:2]] if restored_count else [good[:6], good[:3]]
    tail = [good[:6], good if restored_count else good[:13]]
    if case == "recovered":
        tail = [good, good]
    if case == "wrong":
        tail = [hand[1:], hand[1:]]
    hands = iter([hand, good, *drop, *tail])
    runner, mouse, detector, _ = build([], confirm=False, policy=ScriptedPolicy("discard_10"),
                                       verifier=FakeVerifier([ok()]), verify_discard=True, defer_discard=True)
    runner.max_steps = 1
    runner.advance_timeout = 4
    observer = runner.observe_fn.__self__
    observer.vision.hand_reuse = True
    observer.capture_fn = iter([np.full((100, 400, 3), i, np.uint8) for i in range(6)]).__next__
    detector.verifier = MultiFrameVerifier()
    detector.verifier.update(seen(hand)["hand_cards"])

    def detect(image, **kwargs):
        """使用實際歷史及張數檢查，合成不同的辨識結果。"""
        cards = next(hands)
        state = seen(cards, turn=cards == hand)
        if int(image[0, 0, 0]) == 5:
            if case == "turn":
                state["is_my_turn"] = True
            elif case == "buttons":
                state["action_buttons"] = [dict(name="btn_pass", bbox=(300, 40, 30, 20), confidence=.99)]
        state["verification"] = detector.verifier.update(state["hand_cards"])
        state["validity"] = detector.verifier.validate_state(state["hand_cards"])
        return state

    detector.detect_full_state = detect
    checks, budgets = [], []

    def controls(image):
        """只有連續兩張結算或明確流局才有終局證據。"""
        checks.append(1)
        if case == "draw":
            return {"active_animations": ["anim_round_draw"]}
        if case == "animation":
            return {"active_animations": ["anim_hu"]}
        return {"in_settlement": case == "end" and len(checks) >= 2 or case == "one" and len(checks) == 1}

    detector.detect_controls = controls

    def probe(budget):
        """以假時鐘驗證補查不重設八秒上限或跨越暫停。"""
        budgets.append(budget)
        if case == "late":
            runner._sleep(budget + .1)
            return True
        if case == "interrupt":
            runner.controller.pause()
            runner.controller.resume()
            return True
        if case == "error":
            raise ValueError("unavailable")
        return wait_for_settlement(runner.controller, observer.vision, lambda: case != "focus",
                                   (100, 400), lambda *a, **k: None, timeout=budget,
                                   clock=runner._clock, sleep=runner._sleep) is not None

    runner.discard_end_probe = probe
    runner.game_over_probe = lambda: False
    summary = runner.run()
    step, = runner.records
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    if case in ("turn", "buttons"):
        assert not budgets and not summary.finished and summary.interventions == 1
        assert not step.success and step.error == "DISCARD_UNCONFIRMED"
        return
    if case in ("recovered", "wrong"):
        assert not budgets and step.success == (case == "recovered")
        return
    assert len(budgets) == 1 and 0 < budgets[0] < 4
    assert not step.success and not step.state_verified and step.error == "DISCARD_UNCONFIRMED"
    assert summary.failed == 1 and summary.completed == 0
    assert summary.finished == (case in ("end", "draw"))
    assert summary.interventions == int(not summary.finished)
    checks = step.detail["frame_checks"]
    if restored_count:
        assert [f["count"] for f in checks] == [16, 7, 2, 6, 16]
        assert checks[-1]["reason"] == "unstable" and checks[-1]["stable"] is False
    else:
        assert [f["count"] for f in checks] == [16, 6, 3, 6, 13]
