"""驗證純截圖循環會重拍視覺標記的畫面，並保留副露交接。"""

import pytest

from tests.test_vision_melds import SINGLE_CHI, reaction_state, setup
from tests.test_vision_turns import HAND, OVER, S16, S17, build, state


@pytest.mark.parametrize("signal", [
    {"validity": {"need_recap": True}},
    {"validity": {"is_valid": False}},
    {"verification": {"is_stable": False}},
])
def test_discard_waits_for_usable_observation(signal):
    blocked = {**state(HAND[:-1] + [7]), **signal}
    runner, mouse, _, _ = build([blocked, S17, S16, OVER], confirm=False)

    summary = runner.run()

    assert summary.finished and summary.completed == 1
    assert len(mouse.clicks) == 1


@pytest.mark.parametrize("animating", [False, True])
def test_bad_frame_does_not_allow_reclick_of_same_hand(animating):
    blocked = {
        **state(HAND[:14]), "validity": {"need_recap": True}, "is_animating": animating,
    }
    runner, mouse, _, _ = build([S17, blocked, S17, OVER], confirm=False)

    summary = runner.run()

    assert summary.finished and summary.completed == 1
    assert len(mouse.clicks) == 1


def test_persistent_bad_observation_pauses_without_click():
    blocked = {**S17, "validity": {"need_recap": True}}
    runner, mouse, detector, _ = build([blocked], confirm=False)

    summary = runner.run()

    assert summary.interventions == 1 and not summary.finished
    assert detector.calls == 3
    assert mouse.clicks == []


def test_discard_confirmation_rejects_bad_frame_with_same_tiles():
    blocked = {**S17, "validity": {"need_recap": True}}
    runner, mouse, detector, _ = build([S17, blocked, S17, S16, OVER], refresh_attempts=2)

    summary = runner.run()

    assert summary.finished and summary.completed == 1
    assert detector.calls == 5
    assert len(mouse.clicks) == 1

    runner, mouse, _, _ = build([S17, blocked], refresh_attempts=2)
    summary = runner.run()
    assert summary.error_codes == {"LOW_CONFIDENCE": 1}
    assert mouse.clicks == []


def test_reaction_confirmation_retries_bad_frame_before_click():
    before = reaction_state(SINGLE_CHI, 5, 3, "btn_chi")
    blocked = {**before, "verification": {"is_stable": False}}
    after = state([tile for tile in SINGLE_CHI if tile not in (3, 4)])
    runner, mouse, observer, _ = setup([before, blocked, before, after, after, after, OVER], [])

    summary = runner.run()

    assert summary.finished and summary.completed == 2
    assert observer.vision.detector.calls.count(0) == 3
    assert len(mouse.clicks) == 2


def test_meld_waits_for_stability_after_expected_hand_count_drop():
    before = reaction_state(SINGLE_CHI, 5, 3, "btn_chi")
    after = state([tile for tile in SINGLE_CHI if tile not in (3, 4)])
    blocked = {
        **after, "validity": {"need_recap": True}, "verification": {"is_stable": False},
    }
    own_melds = []
    runner, mouse, observer, _ = setup([before, before, blocked, blocked, after, after, OVER], own_melds)

    summary = runner.run()

    assert summary.finished and summary.completed == 2
    assert observer.vision.detector.calls.count(1) == 3
    assert runner.records[1].detail.get("meld_hand_reused") is True
    assert len(mouse.clicks) == 2 and len(own_melds) == 1
