"""W13 第二輪延遲驗收，使用假滑鼠、合成影像，不啟動遊戲。"""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.controller import AgentController
from src.control.mouse import CountingMouse, MouseController, RepeatClickMouse
from src.control.verifier import frame_diff_ratio
from src.perception.detector import MahjongDetector
from test_interface import run_real_loop, w13_ab
from tests.test_mouse import _FakePyAutoGui
from tests.test_mouse_hover import _module
from tests.test_w13_ab import trial


@pytest.mark.parametrize("case", ["same", "moved", "legacy", "unknown", "single", "pause",
                                  "resume", "stop", "focus", "during_position"])
def test_repeat_hover(case):
    """只略過同座標第二次移動，所有點擊都須通過控制器檢查。"""
    calls, sleeps = [], []
    fake = _module(calls)

    def position():
        """模擬使用者移動游標或查詢期間失焦。"""
        if case == "during_position":
            controller.click_foreground_check = lambda: False
        return (5, 6) if case == "moved" else (3, 4)

    def gap(seconds):
        """在第一次點擊與第二次點擊之間模擬控制狀態改變。"""
        sleeps.append(seconds)
        if case in ("pause", "resume"):
            controller.pause()
            if case == "resume":
                controller.resume()
        elif case == "stop":
            controller.stop()
        elif case == "focus":
            controller.click_foreground_check = lambda: False

    if case != "unknown":
        fake.position = position
    raw = MouseController(hover_delay=.15, sleep=sleeps.append)
    raw.click_spans = []
    repeat = RepeatClickMouse(raw, times=1 if case == "single" else 2, sleep=gap)
    repeat.reuse_hover = case != "legacy"
    mouse = CountingMouse(repeat)
    controller = AgentController(mouse=mouse)
    controller.start()
    with _FakePyAutoGui(fake):
        success = controller.click(3, 4)
    interrupted = case in ("pause", "resume", "stop", "focus", "during_position")
    assert success != interrupted and mouse.count == 1
    if interrupted:
        assert controller.last_interruption.sent == 1
    expected = ["move", "click"]
    waits = [.15]
    if case != "single":
        waits.append(.25)
        if case in ("moved", "legacy", "unknown"):
            expected.append("move")
            waits.append(.15)
        if not interrupted:
            expected.append("click")
    assert [c[0] for c in calls] == expected and sleeps == waits
    assert len(raw.click_spans) == expected.count("click")


@pytest.mark.parametrize("threshold", [0, 1, 25, 254, 255])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_pixels(threshold, stride):
    """非連續選區、各色頻及恰等於門檻的差異均與原公式相同。"""
    a, b = np.random.default_rng(14).integers(0, 256, (2, 60, 100, 3), dtype=np.uint8)
    a[4, 3] = 0
    b[4, 3] = (0, threshold, 0)
    roi = (3, 4, 88, 53)
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))[4:53:stride, 3:88:stride]
    expected = float((delta.max(axis=2) > threshold).mean())
    assert frame_diff_ratio(a, b, roi=roi, pixel_threshold=threshold, downsample=stride) == expected


def test_large_buttons(monkeypatch):
    """一個工作執行緒也能按原順序合併，槓不得蓋過同位置的碰。"""
    detector = MahjongDetector.__new__(MahjongDetector)
    detector.enlarged_btn_templates = dict.fromkeys(["btn_pass", "btn_chi", "btn_gang"])
    detector.enlarged_btn_gray = detector.small_templates_gray = detector.templates = {}
    detector.clahe = SimpleNamespace(apply=lambda image: image)
    calls = []

    def match(gray, roi, gray_templates, templates, keys, threshold, scale, **kw):
        """以固定候選驗證原圖優先、補查順序與碰槓排除。"""
        name = keys[0]
        calls.append(name)
        if name != "btn_peng":
            assert kw["parallel"] is False
        x = {"btn_peng": 0, "btn_gang": 0, "btn_chi": 100, "btn_pass": 200}[name]
        return [dict(name=name, confidence=.95, bbox=(x, 0, 30, 30))]

    monkeypatch.setattr(detector, "_match_buttons_direct", match)
    monkeypatch.setattr(detector, "_recheck_peng", lambda *a: None)
    frame = np.random.default_rng(7).integers(0, 256, (80, 250, 3), dtype=np.uint8)
    with ThreadPoolExecutor(1) as pool:
        detector.template_executor = pool
        found = detector._detect_buttons(frame, dict(left=0, top=0, width=250, height=80),
                                         ["btn_peng", "btn_pass", "btn_chi", "btn_gang"], .4)
    assert calls == ["btn_peng", "btn_pass", "btn_chi", "btn_gang"]
    assert [b["name"] for b in found] == ["btn_peng", "btn_chi", "btn_pass"]


@pytest.mark.parametrize("repeat", [False, True])
def test_launch(trial, monkeypatch, repeat):
    """攔截批次啟動，驗證還原懸停參數與多吃旗標能同時使用。"""
    calls = []

    def fake(cmd, **kw):
        """只解析指令，不開真人桌。"""
        calls.append(run_real_loop.build_parser().parse_args(cmd[4:]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(w13_ab.subprocess, "run", fake)
    args = [str(trial[0]), "play", "--random-table", "--multi-chi", "--live"]
    assert w13_ab.main(args + (["--repeat-hover"] if repeat else [])) == 1
    assert calls[0].repeat_hover is repeat and calls[0].multi_chi
