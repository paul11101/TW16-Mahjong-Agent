"""B 版離線驗收。只用主迴圈正常觀察，所有點擊均為假滑鼠。"""
from types import SimpleNamespace

import pytest

from src.control.action_executor import RetryPolicy
from src.control.game_runner import PHASE_MY_TURN, Snapshot
from src.control.step_trace import StepTracer, load_trace
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_discard_check import seen
from tests.test_retry import FakeVerifier, bad, ok
from tests.test_vision_turns import HAND, build, state, OVER


def setup(frames, *, grace=False, limit=1, **kwargs):
    """每張畫面都只能消費一次，核對不應呼叫第二個讀取迴圈。"""
    events = []
    verifier = FakeVerifier([bad(), ok()] if grace else [ok()])
    runner, mouse, detector, turns = build(
        frames, confirm=False, policy=ScriptedPolicy("discard_33"),
        retry=RetryPolicy(max_retries=2), verifier=verifier, verify_discard=True,
        defer_discard=True, logger=SimpleNamespace(log_event=lambda event, **kw: events.append(event)),
        **kwargs,
    )
    runner.max_steps = limit
    return runner, mouse, detector, events


@pytest.mark.parametrize("grace", [False, True])
@pytest.mark.parametrize("case", ["direct", "draw", "wrong", "unchanged", "different_position",
                                  "animation", "low", "missing", "over", "conflict", "turn_delay"])
def test_pending_result(case, grace, tmp_path):
    """直接差、已摸牌、矛盾與無證據：最終回執、trace、game_step 相符。"""
    good = seen(HAND[:-1])
    wrong = seen(HAND[1:])
    after = {
        "direct": [good], "draw": [seen([*HAND[:-1], 26], turn=True)],
        "wrong": [wrong, wrong], "unchanged": [seen(HAND, turn=True)],
        "different_position": [seen([26, *HAND[:-1]], turn=True)],
        "animation": [dict(good, is_animating=True), good],
        "low": [seen(HAND[:-1], low=[0])], "missing": [state(HAND[:-1], turn=False)],
        "over": [OVER], "conflict": [wrong, good],
        "turn_delay": [seen(HAND[:-1], turn=True), good],
    }[case]
    frames = [seen(HAND, turn=True)] + ([seen(HAND, turn=True)] if grace else []) + after
    runner, mouse, detector, events = setup(frames, grace=grace)
    tracer = StepTracer(tmp_path / "run.trace.jsonl", game_id="g", venue="real_table")
    tracer.write_header()
    runner.turn_fns = tracer.wrap_all(runner.turn_fns)
    summary = runner.run()
    step, = runner.records
    _, (row,) = load_trace(tracer.path)
    passed = case in ("direct", "draw", "animation", "turn_delay")
    assert step.success is passed and step.state_verified is passed
    assert row["success"] is passed and row["state_verified"] is passed
    assert row["error"] == step.error and len(mouse.clicks) == 1
    assert step.ui_action_executed and step.retry_count == 0
    outcomes = [e for e in events if e.event_type in ("action_completed", "action_failed")]
    assert len(outcomes) == 1 and outcomes[0].payload["success"] is passed
    if passed or case in ("wrong", "over", "conflict"):
        assert detector.calls == len(frames)
    if passed:
        assert summary.reason == "max_steps"
        assert step.detail["discard_resolution"] == ("inferred_next_draw" if case == "draw" else "direct")
        assert step.detail["roi_ready_ms"] <= step.latency_ms
    elif case == "over":
        assert summary.reason == "game_over"
    elif case == "wrong":
        assert step.error == "DISCARD_MISMATCH"
    else:
        assert step.error == "DISCARD_UNCONFIRMED"
    assert (row["note"] == "inferred_next_draw") is (case == "draw")


def test_no_success_before_observation():
    """ROI 完成時不得擷取、辨識、寫成功或寫失敗。"""
    runner, mouse, detector, events = setup([])
    result = runner.turn_fns[PHASE_MY_TURN](Snapshot(PHASE_MY_TURN, data=state(HAND)))
    assert result.pending is not None and not result.success
    assert len(mouse.clicks) == 1 and detector.calls == 0
    assert not any(e.event_type in ("action_completed", "action_failed") for e in events)


@pytest.mark.parametrize("mode", ["stop", "pause", "focus", "region", "missing"])
def test_interruption(mode):
    """觀察後代次或區域失效，即使牌差正確也不可放行。"""
    flags = {"focus": True, "region": True}
    runner, mouse, detector, events = setup(
        [seen(HAND, turn=True), seen(HAND[:-1])], foreground_check=lambda: flags["focus"],
        discard_region_guard=lambda: flags["region"],
    )
    original = runner.observe_fn

    def observe():
        """僅在送出後中斷。"""
        snap = original()
        if mouse.clicks:
            if mode == "pause":
                runner.controller.pause()
                runner.controller.resume()
            elif mode == "stop":
                runner.controller.stop()
            elif mode == "missing":
                return None
            else:
                flags[mode] = False
        return snap

    runner.observe_fn = observe
    runner.run()
    step, = runner.records
    assert not step.success and not step.state_verified and step.ui_action_executed
    assert len(mouse.clicks) == 1 and step.error == {
        "focus": "WINDOW_NOT_FOREGROUND", "region": "FRAME_SIZE_CHANGED",
        "missing": "DISCARD_UNCONFIRMED",
    }.get(mode, "CONTROLLER_NOT_RUNNING")


def test_next_draw_consumed_once():
    """推定下一輪後直接使用該次觀察，不多抓一張，也不多等一輪。"""
    from src.strategy.interfaces import Decision

    class Choices:
        """第一步打 33、下一步打 26。"""
        def decide(self, observation, legal):
            """選本輪手中唯一的目標。"""
            return Decision(next(a for a in legal if a.tile in (33, 26)), 1., "test")

    frames = [seen(HAND, turn=True), seen([*HAND[:-1], 26], turn=True), seen(HAND[:-1])]
    runner, mouse, detector, _ = build(
        frames, confirm=False, policy=Choices(), verify_discard=True, defer_discard=True,
        verifier=FakeVerifier([ok(), ok()]),
    )
    runner.max_steps = 2
    assert runner.run().completed == 2
    assert detector.calls == 3 and len(mouse.clicks) == 2
    assert [r.action_id for r in runner.records] == ["discard_33", "discard_26"]
