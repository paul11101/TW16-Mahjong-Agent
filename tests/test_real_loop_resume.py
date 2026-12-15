"""W12 D3 離線測試。以假時鐘、假截圖與假滑鼠重播補花和暫停時機。"""

import json

import numpy as np
import pytest

from src.control.action_executor import PlannedClicks, execute_action
from src.control.controller import AgentController
from src.control.game_runner import PHASE_MY_TURN, PHASE_OVER, PHASE_REACTION, PHASE_WAITING
from src.control.mouse import CountingMouse, MouseController, RepeatClickMouse
from src.control.pipeline import EventIds
from src.control.vision_adapter import DetectorVision, VisionObserver
from test_interface import run_real_loop
from test_interface.fakes import FakeMouse
from tests.helpers import FakeClock
from tests.test_game_runner import make, result, seq, snap
from tests.test_mouse import _FakePyAutoGui
from tests.test_mouse_hover import _module
from tests.test_real_loop import setup_loop
from tests.test_vision_turns import HAND, OVER, S16, S17, SeqDetector, build, state


def initial_runner(states, *, missing=False):
    """用可控的時鐘測試首次有效觀察前後的不同等待規則。"""
    clock = FakeClock()
    frame = np.zeros((100, 400, 3), dtype=np.uint8)
    detector = SeqDetector(states)
    observer = VisionObserver(lambda: None if missing else frame, DetectorVision(detector),
                              startup_timeout=10, clock=clock)
    runner, _ = make(observer.snapshot, lambda s: result(), clock=clock, sleep=clock.sleep,
                     poll_interval=1, pause_timeout=1)
    return runner, detector


@pytest.mark.parametrize("transition", [
    {**S17, "verification": {"is_stable": False}},
    {**S17, "validity": {"need_recap": True}},
    {**S17, "is_animating": True},
    state(HAND[:-1] + [34]),
    state(HAND[:15]),
    state(HAND[:16]),
])
def test_dealing_and_flowers_do_not_consume_three_failures(transition):
    """連續六幀過渡畫面後，只在第一個有效回合執行一次。"""
    runner, detector = initial_runner([transition] * 6 + [S17, OVER])
    summary = runner.run()
    assert summary.finished and summary.completed == 1 and summary.interventions == 0
    assert detector.calls == 8


def test_initial_wait_is_bounded():
    """第十秒仍未穩定就暫停，不能持續等待或點擊。"""
    runner, detector = initial_runner([{**S17, "verification": {"is_stable": False}}])
    summary = runner.run()
    assert detector.calls == 11 and summary.ui_actions == 0
    assert summary.reason == "pause_timeout" and summary.error_codes == {"OBSERVE_FAILED": 1}


def test_capture_error_does_not_get_grace():
    """擷取失敗不是補花，保留三次失敗的上限。"""
    runner, detector = initial_runner([], missing=True)
    summary = runner.run()
    assert summary.duration_s == 3 and detector.calls == 0
    assert summary.error_codes == {"OBSERVE_FAILED": 1}


def test_stable_opponent_turn_ends_initial_grace():
    """先觀察到有效的他家回合後，不再放寬辨識失敗限制。"""
    runner, detector = initial_runner([S16, {**S17, "validity": {"need_recap": True}}])
    summary = runner.run()
    assert detector.calls == 4 and summary.ui_actions == 0
    assert summary.error_codes == {"OBSERVE_FAILED": 1}


def auto_resume(runner, controller):
    """在 runner 開始等人工處理後，模擬使用者按下繼續。"""
    sleep = runner._sleep

    def resume(seconds):
        """只在暫停時恢復，不改變模擬牌桌。"""
        sleep(seconds)
        if controller.is_paused:
            controller.resume()

    runner._sleep = resume


@pytest.mark.parametrize("phase", [PHASE_MY_TURN, PHASE_REACTION])
@pytest.mark.parametrize("error", ["ACTION_TIMEOUT", "ACTION_NOT_STABLE", "NOT_ADVANCED"])
def test_resume_does_not_resend_until_new_observation(phase, error):
    """已點擊失敗或未前進後，原畫面只送一次，新回合仍可正常操作。"""
    calls = []

    def turn(s):
        """首步模擬驗證失敗，或成功後等不到畫面前進。"""
        calls.append(s.fingerprint)
        if len(calls) == 1 and error != "NOT_ADVANCED":
            return result(ok=False, clicked=True, error=error)
        return result()

    count = 5 if error == "NOT_ADVANCED" else 2
    observe = seq([snap(phase, "A")] * count + [snap(phase, "B"), snap(PHASE_OVER)])
    runner, controller = make(observe, turn, advance_timeout=0.5)
    auto_resume(runner, controller)
    summary = runner.run()
    assert summary.finished and summary.error_codes == {error: 1}
    assert calls == ["A", "B"] and summary.ui_actions == 2


def test_animation_does_not_clear_last_click():
    """動畫結束後若仍是同一手牌，不可再點一次。"""
    runner, mouse, _, _ = build([S17, {**S17, "is_animating": True}, S17, OVER], confirm=False)
    assert runner.run().finished
    assert len(mouse.clicks) == 1


def test_real_waiting_allows_next_identical_hand():
    """確實交出回合後摸回同一張牌，仍能出牌。"""
    runner, mouse, _, _ = build([S17, S16, S17, OVER], confirm=False)
    assert runner.run().finished and len(mouse.clicks) == 2


def test_pause_while_observing_disappearing_prompt():
    """同一次辨識內快速暫停與恢復，過期按鈕不能進入決策。"""
    frames = seq([snap(PHASE_REACTION, "pass"), snap(PHASE_WAITING), snap(PHASE_OVER)])

    def observe():
        """在反應畫面即將交給 runner 時暫停後恢復。"""
        screen = frames()
        if screen.phase == PHASE_REACTION:
            controller.pause()
            controller.resume()
        return screen

    runner, controller = make(observe, lambda s: pytest.fail("舊按鈕不應進入操作"))
    summary = runner.run()
    assert summary.finished and summary.ui_actions == 0


def test_pause_during_decision_requires_fresh_hand():
    """決策中快速恢復不能執行舊建議，下一次觀察才可送出。"""
    def turn(s):
        """首輪在建議出牌後、送出座標前觸發暫停。"""
        if s.fingerprint == "old":
            controller.pause()
            controller.resume()
            assert not controller.click(1, 1)
            return result(ok=False, clicked=False, error="CONTROLLER_NOT_RUNNING")
        assert controller.click(2, 2)
        return result()

    runner, controller = make(seq([snap(PHASE_MY_TURN, "old"), snap(PHASE_MY_TURN, "new"),
                                   snap(PHASE_OVER)]), turn)
    assert runner.run().finished
    assert controller.mouse.clicks == [(2, 2)]


@pytest.mark.parametrize("when", ["hover", "gap", "second_hover"])
@pytest.mark.parametrize("event", ["pause", "resume", "stop", "foreground"])
def test_interruption_reports_only_sent_clicks(when, event):
    """模擬移動、懸停或雙擊間隔發生中斷，核對回執、邏輯計數與實體點擊。"""
    calls = []
    stages = iter(("hover", "gap", "second_hover"))

    def interrupt(_):
        """在選定等待點改變控制器或前景狀態。"""
        if next(stages) != when:
            return
        if event == "foreground":
            controller.click_foreground_check = lambda: False
        elif event == "stop":
            controller.stop()
        else:
            controller.pause()
            if event == "resume":
                controller.resume()

    raw = MouseController(hover_delay=0.1, sleep=interrupt)
    mouse = CountingMouse(RepeatClickMouse(raw, times=2, sleep=interrupt))
    controller = AgentController(mouse=mouse)
    controller.start()
    with _FakePyAutoGui(_module(calls)):
        receipt, _ = execute_action(
            "discard_0", 0, lambda: PlannedClicks(((1, 2),), ((1, 2),)), controller,
            game_id="d3", decision_id="d", schema_action=None, next_event_id=EventIds().next,
        )
    sent = int(when != "hover")
    assert sum(c[0] == "click" for c in calls) == mouse.count == sent
    assert not receipt.success and not receipt.state_verified and not receipt.retry_count
    assert receipt.ui_action_executed == bool(sent)
    assert receipt.error_code == ("WINDOW_NOT_FOREGROUND" if event == "foreground" else "CONTROLLER_NOT_RUNNING")
    assert f"已送出 {sent} 下" in receipt.error_message


def test_real_loop_waits_for_initial_stable_frame(monkeypatch, tmp_path):
    """從正式入口重播開局補花，確認沒有提早送出或產生額外步號。"""
    points = setup_loop(monkeypatch, tmp_path, [S17], "--max-steps", "1", "--no-verify",
                        "--poll", "0.005", "--pause-timeout", "0.02", "--trace")
    frames = seq([{**S17, "verification": {"is_stable": False}}] * 5 + [S17])

    def detect(self, frame, scan_secondary_rois=False):
        """開局前五張畫面均未穩定。"""
        assert not points
        return frames()

    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_full_state", detect)
    run_real_loop.main()
    record, = tmp_path.glob("*.game.json")
    summary = json.loads(record.read_text(encoding="utf-8"))["summary"]
    assert summary["interventions"] == 0 and summary["completed"] == 1
    assert len(points) == 2 and points[0] == points[1]


def test_partial_double_click_replay(monkeypatch, tmp_path):
    """第一下後暫停，恢復時同一手牌仍在，回放與事件只可出現一個已送出動作。"""
    points = setup_loop(
        monkeypatch, tmp_path, [S17], "--no-confirm", "--no-verify", "--trace",
        "--poll", "0.005", "--max-steps", "3", "--pause-timeout", "0.05",
    )
    frames = seq([S17, S17, OVER])

    def detect(self, frame, scan_secondary_rois=False):
        """暫停前後保持相同手牌，再顯示終局。"""
        return frames()

    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_full_state", detect)
    original_click = run_real_loop.MouseController.click
    original_gate = run_real_loop.GameRunner._wait_until_running
    controls = []

    def gate(runner):
        """每次回到主迴圈模擬人工恢復，保留真實暫停與恢復事件。"""
        controls.append(runner.controller)
        if runner.controller.is_paused:
            runner.controller.resume()
        return original_gate(runner)

    def interrupt(mouse, x, y):
        """在假滑鼠完成第一下時暫停。"""
        original_click(mouse, x, y)
        controls[-1].pause()

    monkeypatch.setattr(run_real_loop.GameRunner, "_wait_until_running", gate)
    monkeypatch.setattr(run_real_loop.MouseController, "click", interrupt)
    run_real_loop.main()
    record, = tmp_path.glob("*.game.json")
    game = json.loads(record.read_text(encoding="utf-8"))
    step, = game["steps"]
    assert len(points) == 1 and game["summary"]["finished"]
    assert step["ui_action_executed"] and not step["success"] and not step["state_verified"]
    assert step["clicks"] == 1 and step["retry_count"] == 0
    log = tmp_path / (record.name.removesuffix(".game.json") + ".jsonl")
    events = [json.loads(line)["event_type"] for line in log.read_text(encoding="utf-8").splitlines()]
    assert events.count("action_started") == events.count("action_failed") == 1
    assert events.count("game_paused") == events.count("game_resumed") == 1
