"""桌面出牌像素未穩定時的唯讀補驗證及中央箭頭辨識。"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.control.action_executor import RetryPolicy
from src.control.game_runner import PHASE_MY_TURN, Snapshot
from src.control.verifier import VerifyResult
from src.perception.detector import MahjongDetector
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_retry import FakeVerifier, bad, _exec
from tests.test_vision_turns import HAND, build, state


@pytest.mark.parametrize("height", [720, 1080, 1980])
@pytest.mark.parametrize("shape", ["down", "up", "border", "block", "off_center"])
def test_blue_indicator(height, shape):
    """中央向下箭頭才能通過，出牌特效外框及其他藍色區塊不算回合。"""
    image = np.zeros((height, round(height * 1.8), 3), np.uint8)
    x, y = image.shape[1] // 2, round(height * .62)
    if shape == "off_center":
        x += round(height * .09)
    w, h = round(height * .027), round(height * .033)
    blue = (245, 160, 5)
    if shape in ("block", "border"):
        cv2.rectangle(image, (x-w*2, y), (x+w*2, y+h*2), blue, -1 if shape == "block" else 6)
    else:
        top, bottom = (y+h, y) if shape == "up" else (y, y+h)
        cv2.fillConvexPoly(image, np.array([[x-w, top], [x+w, top], [x, bottom]]), blue)
    detector = MahjongDetector.__new__(MahjongDetector)
    detector.default_threshold = .6
    detector.templates = detector.small_templates_gray = {}
    assert detector.detect_turn_and_settlement(image)[0] == (shape == "down")


def unstable():
    """像素已變但未穩定。"""
    return VerifyResult(True, False, 1046, 14, .1447, "ACTION_NOT_STABLE")


@pytest.mark.parametrize("case", ["ok", "wrong", "low", "turn", "animation", "settlement",
                                  "next_turn", "changed", "grace", "focus", "no_change"])
def test_unstable_discard(case):
    """保留原始錯誤，只在兩幀可信且恰少指定牌時接受；永不補點。"""
    after = state(HAND[:-1] if case != "wrong" else HAND[1:], turn=case == "turn",
                  low=(0,) if case == "low" else (), over=case == "settlement")
    after.update(is_animating=case == "animation", verification={"is_stable": True},
                 validity={"is_valid": True})
    events = []
    verifier = FakeVerifier(([bad()] if case == "grace" else []) +
                            [bad("ACTION_NOT_STABLE") if case == "no_change" else unstable()])
    runner, mouse, detector, turns = build(
        [after], confirm=False, policy=ScriptedPolicy("discard_33"),
        retry=RetryPolicy(max_retries=2), verifier=verifier,
        foreground_check=lambda: case != "focus" or not mouse.clicks,
        logger=SimpleNamespace(log_event=lambda event, **kw: events.append(event.payload)),
    )
    detector.detect_controls = lambda _: state([], turn=case == "next_turn")
    frames = np.zeros((2, 100, 400, 3), np.uint8)
    if case == "changed":
        frames[1, 75, 15] = 255
    runner.controller.capture = iter([None, *frames] if case == "grace" else frames).__next__
    result = turns[PHASE_MY_TURN](Snapshot(phase=PHASE_MY_TURN, fingerprint="start", data=state(HAND)))
    ok = case in ("ok", "grace")
    assert result.receipt.state_verified == ok
    assert result.error == (None if ok else "ACTION_NOT_STABLE")
    assert result.receipt.retry_count == 0 and len(mouse.clicks) == 1
    assert verifier.wait_timeouts == ([None, .5] if case == "grace" else [None])
    assert any(e.get("kind") == "vision_discard_confirmed" for e in events) == ok
    if not ok and case != "no_change":
        assert any(e.get("kind") == "vision_discard_unconfirmed" for e in events)


def test_generic_callback_not_used_for_unstable():
    """網頁及一般動作不能憑指紋變化確認出牌。"""
    from test_interface.fakes import FakeMouse

    mouse = FakeMouse()
    receipt, _ = _exec(FakeVerifier([unstable()]), mouse, already_done=lambda: True)
    assert receipt.error_code == "ACTION_NOT_STABLE" and len(mouse.clicks) == 1

