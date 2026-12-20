"""快速重拍和可信反證的離線測試，僅使用假滑鼠。"""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from src.control.errors import ERR_ACTION_TIMEOUT
from src.control.vision_melds import ExpectedMeld, MeldVerifier
from tests.test_vision_melds import SINGLE_CHI, reaction_state, setup
from tests.test_vision_turns import state, OVER

HAND = SINGLE_CHI
LEFT = list(HAND)
LEFT.remove(3)
LEFT.remove(4)


def stable(hand):
    """建立有明確穩定及合法訊號的辨識結果。"""
    return dict(state(hand), verification={"is_stable": True}, validity={"is_valid": True},
                action_buttons=[])


def replay(states, before=HAND):
    """逐幀執行正式副露驗證器。"""
    seq = iter(states)
    ctrl = SimpleNamespace(is_running=True, capture=lambda: np.zeros((100, 400, 3), np.uint8))
    vision = SimpleNamespace(last_back=1, detect=lambda frame: next(seq))
    verifier = MeldVerifier(ExpectedMeld(None, tuple(LEFT)), ctrl, vision, (400, 100), 1,
                            hand_before=before, min_confidence=.6, attempts=len(states),
                            poll_interval=0, sleep=lambda _: None, clock=time.monotonic,
                            foreground_check=None, base_verifier=None)
    return verifier.wait(), verifier


def test_only_two_consecutive_draws_stop_as_failure():
    draw = stable((*HAND, 15))
    states = [dict(draw, verification={"is_stable": False}), draw, draw, draw]
    result, v = replay(states)
    assert result.error == ERR_ACTION_TIMEOUT and not result.verified and v.confirmed_frame is None
    assert len(v.poll_details) == 3
    assert v.poll_details[-1]["early_stop"] == "unchanged_hand_plus_draw"
    assert len(replay(states, None)[1].poll_details) == 4


@pytest.mark.parametrize("change", [
    {"is_animating": True}, {"in_settlement": True}, {"is_my_turn": False},
    {"action_buttons": [{"name": "btn_pass"}]}, {"verification": {}},
    {"validity": {"is_valid": True, "need_recap": True}},
    state((*HAND, 15), low=(0,)), stable((*HAND, 16)), stable(LEFT),
])
def test_interruptions_reset_draw_evidence(change):
    draw = stable((*HAND, 15))
    result, v = replay([draw, {**draw, **change}, draw, stable(LEFT), stable(LEFT)])
    assert result.verified and len(v.poll_details) == 5


def test_same_count_without_original_tiles_does_not_stop():
    wrong = stable((*HAND[1:], 15, 15))
    assert replay([wrong, wrong, stable(LEFT), stable(LEFT)])[0].verified


@pytest.mark.parametrize("change", ["same", "hand", "target", "gone", "kong", "animation", "moved"])
def test_fast_click_guards(change):
    before = {**stable(HAND), **reaction_state(HAND, 5, 3, "btn_chi")}
    original = np.zeros((100, 400, 3), np.uint8)
    if change == "hand":
        original[75, 30] = 1
    runner, mouse, observer, turns = setup(
        [before, before, state(LEFT), state(LEFT), OVER], [],
        reaction_frame_fn=lambda: original, discard_region_guard=lambda: True)
    vision = observer.vision
    vision.scan_reaction_target = True
    controls = {key: before[key] for key in ("action_buttons", "is_my_turn", "is_animating", "in_settlement")}
    if change == "gone":
        controls["action_buttons"] = []
    if change == "kong":
        controls["action_buttons"] = [*before["action_buttons"], dict(before["action_buttons"][0], name="btn_gang")]
    if change == "animation":
        controls["is_animating"] = True
    if change == "moved":
        controls["action_buttons"] = [dict(b, bbox=(270, 40, 30, 20)) for b in before["action_buttons"]]
    vision.detector.detect_controls = lambda frame: controls
    vision._match_reaction_target = lambda frame: before["reaction_target"]
    snap = observer.snapshot()
    assert snap.data["reaction_target"]["player_id"] == 3
    if change == "target":
        vision._match_reaction_target = lambda frame: dict(tile=5, player_id=2)
    turns[snap.phase](snap)
    assert len(mouse.clicks) == int(change in ("same", "hand"))
    assert vision.detector.calls.count(0) == (2 if change == "hand" else 1)


def test_native_kong_rechecked():
    """縮放圖只有碰及過時，仍須找出原尺寸的槓。"""
    from src.control.vision_adapter import DetectorVision
    from tests.test_vision_melds import PONG_HAND

    before = {**stable(PONG_HAND), **reaction_state(PONG_HAND, 33, 2, "btn_peng")}
    frame = np.zeros((200, 800, 3), np.uint8)

    def controls(image):
        """僅原尺寸能看到槓。"""
        buttons = before["action_buttons"] if len(image) == 100 else [
            dict(before["action_buttons"][0], name="btn_gang")]
        return dict(action_buttons=buttons, is_my_turn=False, is_animating=False, in_settlement=False)

    v = DetectorVision(SimpleNamespace(detect_controls=controls), base_height=100, scan_reaction_target=True)
    v.last_state, v.last_back = before, 2.
    v._match_reaction_target = lambda _: before["reaction_target"]
    result = v.refresh_meld(frame, frame.copy(), before, .6)
    assert result["action_buttons"][-1]["name"] == "btn_gang"
