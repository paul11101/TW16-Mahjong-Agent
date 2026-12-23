"""指定牌核對：合成桌面、假滑鼠，不需要真人桌或私人截圖。"""
import numpy as np
import pytest

from src.control.action_executor import RetryPolicy
from src.control.game_runner import PHASE_MY_TURN, PHASE_WAITING, Snapshot
from src.control.verifier import VerifyResult
from src.control.discard_check import removed_tile
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_retry import FakeVerifier, bad, ok
from tests.test_vision_turns import HAND, build, state


def seen(tiles, *, turn=False, stable=True, **extra):
    """建立明確回報穩定性與有效性的畫面。"""
    return dict(state(tiles, turn=turn, **extra), validity={"is_valid": True},
                verification={"is_stable": stable})


@pytest.mark.parametrize("phase", ["initial", "grace"])
@pytest.mark.parametrize("case", ["correct", "wrong", "unchanged", "low", "delay", "conflict",
                                  "animation", "draw", "settlement", "unstable", "missing"])
def test_receipt(phase, case):
    """像素成功仍要確認牌差，未確認不可重點或成功。"""
    good = seen(HAND[:-1])
    wrong = seen(HAND[1:])
    frames = {
        "correct": [good], "wrong": [wrong], "unchanged": [seen(HAND, turn=True)],
        "low": [seen(HAND[:-1], low=[2])], "delay": [seen(HAND[:-1], turn=True), good],
        "conflict": [wrong, good], "animation": [dict(good, is_animating=True)],
        "draw": [seen(HAND)], "settlement": [seen([], over=True)],
        "unstable": [seen(HAND[:-1], stable=False)], "missing": [state(HAND[:-1], turn=False)],
    }[case]
    if phase == "grace":
        frames = [seen(HAND, turn=True), *frames]
    verifier = FakeVerifier([bad(), ok()] if phase == "grace" else [ok()])
    runner, mouse, detector, turns = build(
        frames, confirm=False, policy=ScriptedPolicy("discard_33"),
        retry=RetryPolicy(max_retries=2), verifier=verifier, verify_discard=True,
    )
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND)))
    success = case in ("correct", "delay")
    assert result.success is success and result.receipt.state_verified is success
    assert result.receipt.ui_action_executed and result.receipt.retry_count == 0
    assert len(mouse.clicks) == 1 and detector.calls <= 3
    if case == "wrong":
        assert result.error == "DISCARD_MISMATCH"
        assert detector.calls == len(frames) + 1
    elif not success:
        assert result.error == "DISCARD_UNCONFIRMED"


def test_timeout_wrong_never_enters_grace():
    """先發現錯牌時，即使寬限等待會成功也不能覆蓋。"""
    verifier = FakeVerifier([bad(), ok()])
    runner, mouse, detector, turns = build(
        [seen(HAND[1:])], confirm=False, policy=ScriptedPolicy("discard_33"),
        retry=RetryPolicy(max_retries=2), verifier=verifier, verify_discard=True,
    )
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND)))
    assert result.error == "DISCARD_MISMATCH" and len(mouse.clicks) == 1
    assert verifier.wait_timeouts == [None]


def test_step_22():
    """重現吃後八張暗牌、少一張四筒而非二條。"""
    before = (0, 1, 1, 3, 19, 22, 12, 12)
    assert removed_tile(before, before[:-1]) == 12
    assert removed_tile(before, (12, 12, 22, 3, 1, 1, 0)) == 19
    assert removed_tile(before, before) is None
    assert removed_tile(before, (*before[:6], 8)) is None


@pytest.mark.parametrize("case", ["pause", "focus", "size", "capture", "stop"])
def test_guard(case):
    """跨暫停、停止或失焦時，不能以辨識結果放行。"""
    runner, mouse, detector, turns = build(
        [seen(HAND[:-1])], confirm=False, policy=ScriptedPolicy("discard_33"),
        foreground_check=lambda: case != "focus" or not mouse.clicks,
        verifier=FakeVerifier([ok()]), verify_discard=True,
    )
    ctrl = runner.controller
    ctrl.begin_observation()

    def capture():
        """模擬送出後的中斷。"""
        if case == "pause":
            ctrl.pause()
            ctrl.resume()
        if case == "stop":
            ctrl.stop()
        if case == "capture":
            return None
        return np.zeros((100, 300 if case == "size" else 400, 3), np.uint8)

    ctrl.capture = capture
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND)))
    assert result.error == {"focus": "WINDOW_NOT_FOREGROUND", "size": "FRAME_SIZE_CHANGED",
                            "capture": "CAPTURE_FAILED"}.get(case, "CONTROLLER_NOT_RUNNING")
    assert result.receipt.ui_action_executed and not result.success and len(mouse.clicks) == 1


@pytest.mark.parametrize("case", ["wait", "pause", "reaction", "region"])
def test_waiting_reuse(case):
    """有效等待只消費一次；不快取反應或跨越暫停、區域改變。"""
    from src.control.vision_adapter import DetectorVision, VisionObserver
    from tests.test_vision_turns import SeqDetector

    after = seen(HAND[:-1])
    if case == "reaction":
        after["action_buttons"] = [{"name": "btn_pass"}]
    fresh = SeqDetector([seen(HAND, turn=True)])
    observer = VisionObserver(lambda: np.zeros((100, 400, 3), np.uint8), DetectorVision(fresh))
    current = True
    runner, mouse, detector, turns = build(
        [after], confirm=False, policy=ScriptedPolicy("discard_33"), verifier=FakeVerifier([ok()]),
        verify_discard=True, discard_observer=observer, discard_region_guard=lambda: current,
    )
    assert turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND))).success
    if case == "pause":
        runner.controller.pause()
        runner.controller.resume()
        runner.controller.begin_observation()
    current = case != "region"
    if case == "wait":
        assert observer.snapshot().phase == PHASE_WAITING
        assert fresh.calls == 0
    assert observer.snapshot().phase == PHASE_MY_TURN and fresh.calls == 1


@pytest.mark.parametrize("case", ["pair", "changed", "next", "no_change", "grace"])
def test_unstable_requires_pair(case):
    """未穩定的 ROI 必須有新幀確認，不能只看歷史穩定標記。"""
    unstable = VerifyResult(case != "no_change", False, 10, 1, .2, "ACTION_NOT_STABLE")
    verifier = FakeVerifier([bad(), unstable] if case == "grace" else [unstable])
    frames = ([seen(HAND, turn=True)] if case == "grace" else []) + [seen(HAND[:-1])]
    runner, mouse, detector, turns = build(
        frames, confirm=False, policy=ScriptedPolicy("discard_33"), verifier=verifier,
        retry=RetryPolicy(max_retries=2), verify_discard=True,
    )
    detector.detect_controls = lambda _: state([], turn=case == "next")
    images = np.zeros((3, 100, 400, 3), dtype=np.uint8)
    if case == "changed":
        images[1, 75, 15] = 255
    runner.controller.capture = iter(images).__next__
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND)))
    assert result.success is (case in ("pair", "grace"))
    assert result.receipt.retry_count == 0 and len(mouse.clicks) == 1
    if case == "pair":
        assert detector.calls == 1
    if not result.success:
        assert result.error == "ACTION_NOT_STABLE"


def test_cancel_then_checked_discard():
    """只核對取消後的出牌，不把取消本身當作棄牌。"""
    from src.control.mouse import RepeatClickMouse
    from test_interface.run_real_loop import single_button_click
    from tests.test_kong_prompt import prompt, cleared

    before, _, melds = prompt()
    clean = cleared(before)
    remaining = [int(card["name"]) for card in clean["hand_cards"]]
    remaining.remove(4)
    runner, mouse, _, turns = build(
        [before, clean, clean, seen(remaining)], own_melds=melds,
        single_click=lambda: single_button_click(repeat), policy=ScriptedPolicy("discard_4"),
        verifier=FakeVerifier([ok()]), verify_discard=True,
    )
    repeat = RepeatClickMouse(mouse, times=2, gap=0)
    runner.controller.mouse = repeat
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=before))
    assert result.success and len(mouse.clicks) == 3 and mouse.clicks[1] == mouse.clicks[2]


@pytest.mark.parametrize("end", [False, True])
def test_final_step_or_settlement(end):
    """最後一步先核對才停止；結算不能補成成功。"""
    frames = [seen(HAND, turn=True), seen([], over=True) if end else seen(HAND[:-1])]
    runner, mouse, _, _ = build(
        frames, confirm=False, policy=ScriptedPolicy("discard_33"), verifier=FakeVerifier([ok()]),
        verify_discard=True,
    )
    runner.max_steps = 1
    runner.game_over_probe = lambda: end
    summary = runner.run()
    assert summary.reason == ("game_over" if end else "max_steps")
    assert runner.records[0].state_verified is not end and len(mouse.clicks) == 1


@pytest.mark.parametrize("used", [(3, 4), (33, 33)])
def test_meld_hand_checked(used):
    """吃碰後已確認的 14 張暗牌，出牌後必須剩正確的 13 張。"""
    from tests.test_vision_melds import PONG_HAND, SINGLE_CHI
    from src.rules.game_state import Meld
    from src.common.schemas import ActionType

    hand = list(PONG_HAND if used[0] == 33 else SINGLE_CHI)
    for tile in used:
        hand.remove(tile)
    pong = used[0] == 33
    meld = Meld(meld_type=ActionType.PONG if pong else ActionType.CHI,
                tiles=[*used, 33 if pong else 5], from_player=2 if pong else 3)
    runner, mouse, _, turns = build(
        [seen(hand[:-1])], policy=ScriptedPolicy(f"discard_{hand[-1]}"), own_melds=[meld],
        verifier=FakeVerifier([ok()]), verify_discard=True,
    )
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(hand),
                                           detail={"meld_hand_reused": True}))
    assert result.success and len(mouse.clicks) == 1


@pytest.mark.parametrize("case", ["conflict", "error", "settlement", "exhausted"])
def test_timeout_stops_when_evidence_is_final(case):
    """有矛盾、終局、讀取異常或已用盡預算時，不再以 grace 改判。"""
    frames = {
        "conflict": [seen(HAND[1:]), seen(HAND[:-1]), seen(HAND[1:])],
        "settlement": [seen([], over=True), seen(HAND[:-1])],
        "error": [seen(HAND[:-1])],
        "exhausted": [seen(HAND[1:], stable=False)],
    }[case]
    verifier = FakeVerifier([bad(), ok()])
    runner, mouse, detector, turns = build(
        frames, confirm=False, policy=ScriptedPolicy("discard_33"), verifier=verifier,
        retry=RetryPolicy(max_retries=2), verify_discard=True,
    )
    if case == "error":
        def fail(*args, **kwargs):
            """模擬點擊後的辨識錯誤。"""
            raise RuntimeError("detector failed")
        detector.detect_full_state = fail
    result = turns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND)))
    assert result.receipt.ui_action_executed and not result.receipt.state_verified
    assert not result.success and len(mouse.clicks) == 1
    assert verifier.wait_timeouts == [None] and detector.calls <= 3
