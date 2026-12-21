"""W13 第六批五筒出牌後，張數驟降時的唯讀補驗證與啟動計時。"""
import json

import numpy as np
import pytest

from src.perception.verifier import MultiFrameVerifier
from test_interface import run_real_loop
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_discard_check import seen
from tests.test_real_loop import setup_loop
from tests.test_retry import FakeVerifier, ok
from tests.test_vision_turns import build, S17


@pytest.mark.parametrize("case", ["recover", "wrong", "wrong_first", "low_first", "persistent",
                                  "missing", "deadline", "pause", "disabled", "ordinary"])
def test_five_dots(case):
    """重現 17→16→5→5，首幀正確也不能單獨放行。"""
    hand = [18, 19, 22, 23, 23, 25, 25, 26, 26, 14, 16, 17, 28, 30, 30, 31, 13]
    good, wrong = hand[:-1], hand[1:]
    first = wrong if case == "wrong_first" else good
    recovered = wrong if case == "wrong" else good
    # 兩組不同的五張牌面，觸發真實多幀驗證器的未穩定及張數驟降。
    short = [good[:5], good[-5:]] if case != "ordinary" else [good[:15], good[1:]]
    tail = [good[:5], good[-5:]] if case == "persistent" else [recovered, recovered]
    runner, mouse, detector, _ = build([], confirm=False, policy=ScriptedPolicy("discard_13"),
                                       verifier=FakeVerifier([ok()]), verify_discard=True, defer_discard=True)
    runner.max_steps = 1
    observer = runner.observe_fn.__self__
    observer.vision.hand_reuse = case != "disabled"
    detector.verifier = MultiFrameVerifier()
    detector.verifier.update(seen(hand)["hand_cards"])
    detector.detect_controls = lambda _: pytest.fail("測試每幀手牌區都不同")
    hands = [hand, first, *short, *tail]
    calls = []

    def detect(image, **kwargs):
        """以真實歷史穩定門檻核對合成辨識結果。"""
        i = len(calls)
        calls.append(i)
        state = seen(hands[i], turn=i == 0, low=[0] if i == 1 and case == "low_first" else [])
        cards = state["hand_cards"]
        state["verification"] = detector.verifier.update(cards)
        state["validity"] = detector.verifier.validate_state(cards)
        if case == "pause" and i == 4:
            runner.controller.pause()
            runner.controller.resume()
        return state

    detector.detect_full_state = detect
    frames = [np.full((100, 400, 3), i, np.uint8) for i in range(6)]
    if case == "missing":
        frames[2] = None
    observer.capture_fn = iter(frames).__next__
    if case == "deadline":
        runner.advance_timeout = .5
    runner.run()
    step, = runner.records
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    assert step.success is (case == "recover") and step.state_verified == step.success
    if case in ("recover", "wrong", "persistent"):
        assert len(calls) == 6 and step.detail["count_recheck_frames"] == 2
    elif case == "pause":
        assert step.error == "CONTROLLER_NOT_RUNNING" and len(calls) == 5
    else:
        assert len(calls) <= 4 and "count_recheck_frames" not in step.detail
    if case == "recover":
        assert step.detail["discard_resolution"] == "direct"
    elif case != "pause":
        assert step.error == "DISCARD_UNCONFIRMED"


def test_startup_metrics(monkeypatch, tmp_path, capsys):
    """啟動耗時寫入既有設定事件，使用假視窗及假滑鼠。"""
    setup_loop(monkeypatch, tmp_path, [S17], "--max-steps", "1", "--no-verify")
    run_real_loop.main()
    assert "啟動分段" in capsys.readouterr().out
    events = [json.loads(line)["payload"] for line in next(tmp_path.glob("*.jsonl")).read_text(
        encoding="utf8").splitlines()]
    data, = [e["startup_ms"] for e in events if e.get("kind") == "vision_settings"]
    assert all(data[k] >= 0 for k in ("arguments", "policy", "window", "vision", "mouse"))
