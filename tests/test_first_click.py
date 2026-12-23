"""首點前的連續提示計時、等待週期與假滑鼠回放。"""
import json
import time
from types import SimpleNamespace

import pytest

from src.control.game_runner import PHASE_MY_TURN, PHASE_WAITING, Snapshot
from test_interface import run_real_loop
from tests.test_discard_pending import setup
from tests.test_real_loop import setup_loop
from tests.test_vision_turns import S17


def sequence():
    """每幀擷取 50 ms，辨識 500 ms，時鐘完全離線。"""
    ctrl = SimpleNamespace(pause_count=0, observation_current=True, now=0.)

    def grab():
        """模擬擷取。"""
        ctrl.now += .05
        return object()

    ctrl.capture = grab
    timing = run_real_loop._TurnTiming(ctrl, lambda: ctrl.now)
    vision = SimpleNamespace(last_state={})

    def sample(phase=None, signal=True, invalid=False, cached=False):
        """模擬一次觀察與多幀穩定結果。"""
        def snapshot():
            """快取不走擷取或辨識。"""
            if not cached:
                timing.capture()
                ctrl.now += .5
                vision.last_state = dict(is_my_turn=signal, validity=dict(need_recap=invalid),
                                         verification=dict(is_stable=phase is not None))
            return Snapshot(phase) if phase else None

        return timing.observe(SimpleNamespace(snapshot=snapshot, vision=vision))

    return ctrl, timing, sample


def test_first_frame_and_ready():
    """首次攝得提示至就緒包含兩次辨識及第二次擷取。"""
    ctrl, timing, sample = sequence()
    sample()
    assert timing.paced
    ctrl.now += .03
    row = sample(PHASE_MY_TURN).detail
    assert row == dict(turn_frames=2, turn_observe_ms=1080, turn_detect_ms=1000,
                       turn_capture_ms=50, turn_gap_ms=30)
    assert not timing.paced
    assert sample(PHASE_MY_TURN).detail["turn_frames"] == 1


@pytest.mark.parametrize("interrupt", ["pause", "missing", "cached", "stale"])
def test_resets(interrupt):
    """中斷不可污染下次首點樣本。"""
    ctrl, timing, sample = sequence()
    sample()
    if interrupt == "pause":
        ctrl.pause_count += 1
    elif interrupt == "stale":
        ctrl.observation_current = False
        sample()
        ctrl.observation_current = True
    else:
        sample(PHASE_WAITING, signal=False, cached=interrupt == "cached")
        assert timing.paced == (interrupt == "missing")
    assert sample(PHASE_MY_TURN).detail["turn_observe_ms"] == 500
    sample(invalid=True)
    assert not timing.paced


@pytest.mark.parametrize("elapsed,eligible,failures,expected", [
    (.1, True, 0, .2), (.55, True, 1, .03), (.55, True, 2, .3), (.55, False, 0, .3),
])
def test_poll(elapsed, eligible, failures, expected):
    """扣除觀察時間，連續失敗及舊入口保留完整延遲。"""
    runner, *_ = setup([S17])
    sleeps = []
    runner._sleep = sleeps.append
    runner.poll_interval = .3
    runner._clock = lambda: elapsed
    runner._observe_failures = failures
    runner.paced_poll = lambda: eligible
    runner._wait_poll(0.)
    runner._wait_poll(None)
    assert sleeps == pytest.approx([expected, .3])


def test_first_click_replay(monkeypatch, tmp_path, capsys):
    """驗證桌面入口、雙擊次數、摘要及回放欄位。"""
    points = setup_loop(monkeypatch, tmp_path, [S17], "--max-steps", "1", "--no-verify")

    class TimedMouse(run_real_loop.MouseController):
        """只記錄呼叫時間和位置。"""
        def click(self, x, y):
            """不操作系統滑鼠。"""
            start = time.perf_counter()
            super().click(x, y)
            self.click_spans.append((start, time.perf_counter()))

    monkeypatch.setattr(run_real_loop, "MouseController", TimedMouse)
    run_real_loop.main()
    assert len(points) == 2 and "首次拍到提示至首點" in capsys.readouterr().out
    game = json.loads(next(tmp_path.glob("*.game.json")).read_text(encoding="utf8"))
    row = game["steps"][0]["detail"]
    assert row["turn_frames"] == 1
    assert row["signal_to_click_ms"] == pytest.approx(row["turn_observe_ms"] + row["ready_to_click_ms"])

@pytest.mark.parametrize("paced,expected", [(False, 2.1), (True, 1.56)])
def test_turn_sequence(paced, expected):
    """等待、提示未穩、就緒三幀各 500 ms，核對實際進入假滑鼠的時間。"""
    from tests.test_discard_check import seen
    from tests.test_vision_turns import HAND

    runner, mouse, detector, _ = setup([
        seen(HAND[:-1]), seen(HAND, turn=True, stable=False), seen(HAND, turn=True), seen(HAND[:-1]),
    ])
    runner.poll_interval = .3
    observer = runner.observe_fn.__self__
    timing = run_real_loop._TurnTiming(runner.controller, runner._clock)
    observer.capture_fn = timing.capture
    runner.observe_fn = lambda: timing.observe(observer)
    if paced:
        runner.paced_poll = lambda: timing.paced
    detect = detector.detect_full_state
    click = mouse.click
    calls = []
    start = runner._clock()

    def slow_detection(*args, **kwargs):
        """只推進假時鐘。"""
        runner._sleep(.5)
        return detect(*args, **kwargs)

    def stamp(x, y):
        """記錄假滑鼠執行時刻。"""
        calls.append(runner._clock() - start)
        click(x, y)

    detector.detect_full_state = slow_detection
    mouse.click = stamp
    assert runner.run().completed == 1
    assert calls == pytest.approx([expected])
    assert runner.records[0].detail["turn_frames"] == 2
    assert detector.calls == 4
