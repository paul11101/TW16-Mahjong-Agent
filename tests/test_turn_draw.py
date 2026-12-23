"""重現隨機桌第十批的取消後摸牌、出牌後快速輪回。"""
import pytest

from src.control.game_runner import PHASE_REACTION, Snapshot
from src.control.verifier import VerifyResult
from tests.test_discard_check import seen
from tests.test_discard_draw import desktop
from tests.test_pass_unstable import prompt
from tests.test_retry import FakeVerifier
from tests.test_vision_turns import HAND, build


def unstable():
    """模擬點擊後區域有改變但未穩定。"""
    return VerifyResult(True, False, 1015, 13, .8, "ACTION_NOT_STABLE")


@pytest.mark.parametrize("case", ["draw", "same", "wrong", "low", "buttons", "animation",
                                  "over", "focus", "turn_lost", "dirty_initial", "invalid"])
def test_pass_then_draw(case):
    """只亮箭頭不足以放行，原手牌須完整保留。"""
    old = dict(prompt(31, 3), validity={"is_valid": True}, verification={"is_stable": True})
    draw = seen(HAND, turn=True, stable=False)
    fresh = {
        "same": seen(HAND[:-1], turn=True), "wrong": seen([6, *HAND[1:]], turn=True),
        "low": seen(HAND, turn=True, low=[16]), "buttons": dict(draw, action_buttons=[{}]),
        "animation": dict(draw, is_animating=True), "over": dict(draw, in_settlement=True),
        "turn_lost": dict(draw, is_my_turn=False), "invalid": dict(draw, validity={}),
    }.get(case, draw)
    fresh.setdefault("action_buttons", [])
    runner, mouse, detector, turns = build(
        [old, fresh], verifier=FakeVerifier([unstable()]),
        foreground_check=lambda: case != "focus" or detector.calls < 2,
    )
    detector.detect_controls = lambda image: dict(
        is_my_turn=True, is_animating=False, in_settlement=False,
        action_buttons=[{}] if case == "dirty_initial" else [],
    )
    result = turns[PHASE_REACTION](Snapshot(PHASE_REACTION, data=old, detail={
        "buttons": ["pass", "pong"], "reaction_target": old["reaction_target"]}))
    assert result.success is (case == "draw")
    assert len(mouse.clicks) == 1 and result.receipt.retry_count == 0
    assert detector.calls <= 2


@pytest.mark.parametrize("case", ["draw", "wrong", "low", "conflict", "unstable", "same",
                                  "animation", "buttons", "turn_lost", "over", "no_delta"])
def test_discard_then_draw(case):
    """三幀依序核對少一張、下次摸牌與穩定的獨立複核。"""
    waiting = seen(HAND[:-1], stable=False)
    if case == "wrong":
        waiting = seen(HAND[1:], stable=False)
    elif case == "no_delta":
        waiting = seen(HAND, turn=True)
    tiles = [*HAND[:-1], 26]
    middle = seen(tiles, turn=True, stable=False)
    end = seen(tiles, turn=True)
    if case == "same":
        middle, end = seen(HAND, turn=True), seen(HAND, turn=True)
    middle = {
        "low": seen(tiles, turn=True, low=[2]), "conflict": seen([*HAND[:-1], 25], turn=True),
        "animation": dict(middle, is_animating=True), "buttons": dict(middle, action_buttons=[{}]),
        "turn_lost": dict(middle, is_my_turn=False), "over": dict(middle, in_settlement=True),
    }.get(case, middle)
    if case == "unstable":
        end = middle
    runner, mouse, events = desktop([seen(HAND, turn=True), waiting, middle, end],
                                    [unstable()], confirm=False)
    runner.run()
    step, = runner.records
    assert step.success is (case == "draw")
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    if case == "draw":
        assert any(e.payload.get("reason") == "discard_then_draw" for e in events)
