"""W13 出牌重拍控制區快取、退回原因與實體點擊計時。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.control import mouse
from src.control.vision_adapter import _frame_check
from src.perception.verifier import MultiFrameVerifier
from tests.test_discard_check import seen
from tests.test_discard_pending import setup
from tests.test_mouse import _FakePyAutoGui
from tests.test_mouse_hover import _module
from tests.test_vision_turns import HAND
from tests.test_w13_hand_reuse import controls


@pytest.mark.parametrize("change", ["none", "outside", "animation", "arrow", "buttons",
                                    "settlement", "hand", "disabled", "old_turn"])
def test_controls(change):
    """重拍必須保留新幀歷史；控制區或手牌變化立即回退。"""
    before = seen(HAND, turn=True)
    first = seen(HAND[:-1], stable=False)
    first.update(controls(change == "old_turn"))
    # 分開箭頭與手牌區，讓兩者可獨立變動。
    for card in first["hand_cards"]:
        card["bbox"] = (card["bbox"][0], 76, 15, 18)
    runner, clicks, detector, _ = setup([before, first, seen(HAND[:-1])])
    observer = runner.observe_fn.__self__
    vision = observer.vision
    vision.hand_reuse = True
    vision.reuse_discard_controls = change != "disabled"
    detector.verifier = MultiFrameVerifier()
    for state in (before, before, first):
        verification = detector.verifier.update(state["hand_cards"])
    assert not verification["is_stable"]
    calls = []

    def fresh(frame):
        """記錄控制模板是否重新執行。"""
        calls.append(1)
        return controls(False)

    detector.detect_controls = fresh
    frames = [np.zeros((100, 400, 3), np.uint8) for _ in range(3)]
    points = dict(outside=(10, 15), animation=(33, 120), arrow=(62, 186),
                  buttons=(47, 360), settlement=(97, 40), hand=(82, 15))
    if change in points:
        frames[2][points[change]] = 1
    observer.capture_fn = iter(frames).__next__
    assert runner.run().completed == 1 and len(clicks.clicks) == 1
    detail = runner.records[0].detail
    hit = change in ("none", "outside")
    assert detail["control_hits"] == int(hit)
    assert detail["hand_row_hits"] == int(change != "hand")
    assert len(calls) == int(not hit and change != "hand")
    assert [f["reason"] for f in detail["frame_checks"]] == ["unstable", "observed"]
    if hit:
        assert detector.calls == 2
        assert detector.verifier.history[-1] == detector.verifier.history[-2]


def test_invalid_reason():
    """無效牌列和單純未穩定分開記錄。"""
    data = seen(HAND[:-1], stable=False)
    data["validity"] = dict(is_valid=False, need_recap=True, reasons=["low"])
    report = _frame_check(data, "full", 0)
    assert report["reason"] == "invalid" and report["validity"] == ["low"]


def test_physical_timestamps(monkeypatch):
    """首點在移動及懸停後，末點包含連點間隔與滑鼠呼叫。"""
    calls = []
    stamps = iter([1., 1.1, 1.6, 1.7])
    monkeypatch.setattr(mouse, "time", SimpleNamespace(perf_counter=lambda: next(stamps)))
    raw = mouse.MouseController(hover_delay=.15, sleep=lambda _: None)
    raw.click_spans = []
    with _FakePyAutoGui(_module(calls)):
        mouse.RepeatClickMouse(raw, sleep=lambda _: None).click(3, 4)
    assert raw.click_spans == [(1., 1.1), (1.6, 1.7)]
    assert [c[0] for c in calls] == ["move", "click", "move", "click"]


def test_timing_includes_pending():
    """每步清空舊時間，補驗證結束後才記錄點擊後耗時。"""
    import time
    runner, fake, _, events = setup([seen(HAND, turn=True), seen(HAND[:-1])])
    runner.logger = SimpleNamespace(log_event=lambda event, **kw: events.append(event))
    runner._next_event_id = lambda: f"test_{len(events)}"
    runner.click_spans = [(0., 0.)]
    original = fake.click

    def timed(x, y):
        """模擬雙擊的兩次實體呼叫。"""
        original(x, y)
        for _ in range(2):
            runner.click_spans.append((time.perf_counter(), time.perf_counter()))

    fake.click = timed
    assert runner.run().completed == 1
    detail = runner.records[0].detail
    assert detail["physical_calls"] == 2
    assert detail["ready_to_click_ms"] >= 0 and detail["click_span_ms"] >= 0
    assert detail["post_click_ms"] + .01 >= detail["observation_ms"]
    assert sum(e.payload.get("kind") == "click_timing" for e in events) == 1


def test_summary_and_replay(monkeypatch, tmp_path, capsys):
    """假滑鼠走完整入口，反應和出牌分列，回放保留每步時間。"""
    import json
    import time
    from test_interface import run_real_loop
    from tests.test_real_loop import setup_loop
    from tests.test_vision_turns import S16, S17

    cancel = {**S16, "action_buttons": [
        {"name": "btn_pass", "bbox": (300, 40, 30, 20), "confidence": .95},
    ]}
    points = setup_loop(monkeypatch, tmp_path, [cancel, S17], "--max-steps", "2", "--no-verify")
    base = run_real_loop.MouseController

    class TimedMouse(base):
        """為測試滑鼠提供實體呼叫時間。"""
        def click(self, x, y):
            """記錄一次假點擊。"""
            start = time.perf_counter()
            super().click(x, y)
            self.click_spans.append((start, time.perf_counter()))

    monkeypatch.setattr(run_real_loop, "MouseController", TimedMouse)
    run_real_loop.main()
    console = capsys.readouterr().out
    assert "反應分段" in console and "出牌分段" in console and len(points) == 3
    game = json.loads(next(tmp_path.glob("*.game.json")).read_text(encoding="utf8"))
    assert [r["detail"]["physical_calls"] for r in game["steps"]] == [1, 2]
