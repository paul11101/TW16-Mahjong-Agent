"""重複摸牌位置、逾時補驗證和重拍間隔的離線回歸測試。"""
from types import SimpleNamespace

import pytest

from src.control.action_executor import RetryPolicy
from src.control.step_trace import StepTracer, load_trace
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_discard_check import seen
from tests.test_retry import FakeVerifier, bad, ok
from tests.test_vision_turns import HAND, build


def desktop(frames, results, tile=33, **kwargs):
    """建立只記錄點擊、不操作桌面的單步測試。"""
    events = []
    runner, mouse, detector, _ = build(
        frames, policy=ScriptedPolicy(f"discard_{tile}"), retry=RetryPolicy(max_retries=2),
        verifier=FakeVerifier(results), verify_discard=True, defer_discard=True,
        logger=SimpleNamespace(log_event=lambda event, **kw: events.append(event)), **kwargs,
    )
    runner.max_steps = 1
    return runner, mouse, events


@pytest.mark.parametrize("gap,confirm,right", [(4, True, True), (0, True, False),
                                               (4, False, False), (20, True, False)])
def test_nine(gap, confirm, right):
    """首尾九萬只有經過重拍且末張獨立時才改選右側。"""
    hand = [8, 18, 20, 21, 25, 9, 10, 11, 12, 12, 13, 13, 15, 28, 29, 31, 8]
    initial = seen(hand, turn=True)
    initial["hand_cards"][-1]["bbox"] = (330 + gap, 60, 15, 30)
    frames = [initial] * (1 + int(confirm)) + [seen(hand[:-1])]
    runner, mouse, _ = desktop(frames, [ok()], tile=8, confirm=confirm)
    assert runner.run().completed == 1
    assert mouse.clicks == [((342 + gap) if right else 22, 82)]


@pytest.mark.parametrize("grace", [False, True])
@pytest.mark.parametrize("case", ["draw", "same", "wrong", "position", "low", "conflict",
                                  "buttons", "animation", "unstable", "settlement"])
def test_timeout_draw(tmp_path, grace, case):
    """一次點擊、獨立複核、唯一回執；不採用矛盾或有干擾的摸牌。"""
    before = seen(HAND, turn=True)
    draw = seen([*HAND[:-1], 26], turn=True)
    first, second = {
        "draw": (seen([*HAND[:-1], 26], turn=True, stable=False), draw),
        "same": (before, before),
        "wrong": (seen([*HAND[1:], 26], turn=True), draw),
        "position": (seen([26, *HAND[:-1]], turn=True), draw),
        "low": (seen([*HAND[:-1], 26], turn=True, low=[0]),) * 2,
        "conflict": (draw, seen([*HAND[:-1], 25], turn=True)),
        "buttons": (draw, dict(draw, action_buttons=[{"name": "pass"}])),
        "animation": (draw, dict(draw, is_animating=True)),
        "unstable": (draw, seen([*HAND[:-1], 26], turn=True, stable=False)),
        "settlement": (draw, dict(draw, in_settlement=True)),
    }[case]
    runner, mouse, events = desktop([before] * (1 + int(grace)) + [first, second],
                                    [bad(), bad()], confirm=False, debug_dir=tmp_path)
    tracer = StepTracer(tmp_path / "run.trace.jsonl", game_id="g", venue="real_table")
    tracer.write_header()
    runner.turn_fns = tracer.wrap_all(runner.turn_fns)
    runner.run()
    step, = runner.records
    _, (row,) = load_trace(tracer.path)
    passed = case == "draw"
    assert step.success is passed and step.state_verified is passed
    assert (row["note"] == "inferred_next_draw") is passed
    assert row["success"] is passed and row["error"] == step.error
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    outcomes = [e for e in events if e.event_type in ("action_completed", "action_failed")]
    assert len(outcomes) == 1 and outcomes[0].payload["success"] is passed
    polls = [e.payload for e in events if e.payload.get("kind") == "vision_discard_poll"]
    assert polls and len(polls) == len(list(tmp_path.glob("*.png")))
    assert all((tmp_path / p["image"]).stat().st_size > 0 for p in polls)
    if passed:
        assert len(polls) == 1 + int(grace)
        assert polls[-1]["draw_candidate"] and polls[-1]["added"] == [26]


@pytest.mark.parametrize("duration,interval", [(.05, .2), (.4, .4)])
def test_poll_interval(duration, interval):
    """辨識已超過輪詢間隔時不再疊加睡眠。"""
    runner, mouse, _ = desktop([seen(HAND, turn=True)] * 2 + [seen(HAND[:-1])],
                               [ok()], confirm=False)
    observe = runner.observe_fn
    stamps = []

    def timed():
        """以假時鐘模擬觀察成本。"""
        if mouse.clicks:
            stamps.append(runner._clock())
            runner._clock.sleep(duration)
        return observe()

    runner.observe_fn = timed
    assert runner.run().completed == 1
    assert stamps[1] - stamps[0] == pytest.approx(interval)


def test_poll_save_failure(tmp_path):
    """存圖失敗要有診斷，不能觸發額外點擊。"""
    def broken(path, image):
        """模擬佇列無法接收截圖。"""
        raise OSError("queue unavailable")

    draw = seen([*HAND[:-1], 26], turn=True)
    runner, mouse, events = desktop([seen(HAND, turn=True), draw, draw], [bad()],
                                    confirm=False, debug_dir=tmp_path, queue_image=broken)
    assert runner.run().completed == 1 and len(mouse.clicks) == 1
    poll, = [e.payload for e in events if e.payload.get("kind") == "vision_discard_poll"]
    assert poll["image_error"] == "queue unavailable"


def test_interrupted_candidate():
    """候選出現後若曾暫停，禁止確認。"""
    draw = seen([*HAND[:-1], 26], turn=True)
    runner, mouse, _ = desktop([seen(HAND, turn=True), draw, draw], [bad()], confirm=False)
    observe = runner.observe_fn

    def interrupt():
        """跨暫停代次的觀察不可採用。"""
        snap = observe()
        if mouse.clicks:
            runner.controller.pause()
            runner.controller.resume()
        return snap

    runner.observe_fn = interrupt
    runner.run()
    step, = runner.records
    assert not step.success and step.error == "CONTROLLER_NOT_RUNNING"
    assert len(mouse.clicks) == 1
