"""使用既有流局模板、假滑鼠及合成桌面，驗證不等結算、不中途跨局。"""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.control.draw_banner import DrawBanner
from src.control.game_runner import PHASE_OVER
from src.control.vision_adapter import DetectorVision, VisionObserver
from src.perception.verifier import MultiFrameVerifier
from test_interface.run_real_loop import wait_for_settlement
from tests.helpers import FakeClock
from tests.test_discard_check import seen
from tests.test_discard_pending import setup
from tests.test_vision_turns import HAND


@pytest.fixture
def banner():
    """直接使用專案模板；沒有本機資料時明確跳過。"""
    path = Path("data/samples/anim_round_draw.png")
    if not path.exists():
        pytest.skip("需要既有流局模板")
    image = cv2.imread(str(path))
    return image, DrawBanner(image, 1980)


def scene(image, percent):
    """在遊戲中央合成單幀流局橫幅，縮回桌面擷取尺寸。"""
    background = np.full((1980, 3621, 3), 100, np.uint8)
    part = cv2.resize(image, None, fx=percent/100, fy=percent/100)
    background[750:750+part.shape[0], 1300:1300+part.shape[1]] = part
    return cv2.resize(background, (2880, 1575))


@pytest.mark.parametrize("percent", [90, 95, 100, 105, 110])
def test_banner_before_new_round(banner, percent):
    """下一幀直接發新牌，本局仍須在單幀流局時停止。"""
    image, matcher = banner
    draw = scene(image, percent)
    vision = DetectorVision(SimpleNamespace())
    vision.draw_check = matcher.match
    frames = iter([draw, "next_round"])
    snap = VisionObserver(lambda: next(frames), vision, startup_timeout=10).snapshot()
    assert snap.phase == PHASE_OVER and snap.detail["round_draw"]
    assert next(frames) == "next_round"


def test_no_false_end(banner):
    """空畫面、只有半個橫幅或左右相反的字樣都不收尾。"""
    image, matcher = banner
    assert not matcher.match(np.zeros((720, 1280, 3), np.uint8))
    assert not matcher.match(scene(image[:, ::-1], 100))
    half = image.copy()
    half[:, :half.shape[1]//2] = 100
    assert not matcher.match(scene(half, 100))


def test_wait_without_settlement(banner):
    """攤牌期間只出現一次縮小橫幅，不能再等結算。"""
    image, matcher = banner
    frame = scene(image, 95)
    vision = DetectorVision(SimpleNamespace(detect_controls=lambda _: pytest.fail("不應再等結算")))
    vision.draw_check = matcher.match
    ctrl = SimpleNamespace(observation_current=True, capture=lambda: frame)
    clock = FakeClock()
    events = []
    result = wait_for_settlement(ctrl, vision, lambda: True, frame.shape[:2],
                                 lambda kind, **kw: events.append(kw), clock=clock, sleep=clock.sleep)
    assert result is frame and events[-1]["reason"] == "round_draw"


@pytest.mark.parametrize("case", ["draw", "normal", "pause"])
def test_extra_probe(case):
    """只有張數驟降時才補抓；跨暫停作廢，終局也不算出牌成功。"""
    good = HAND[:-1]
    hands = [HAND, good, good[:6], good[:3], good, good]
    if case == "normal":
        hands = [HAND, good, good]
    runner, mouse, detector, _ = setup([])
    observer = runner.observe_fn.__self__
    observer.vision.hand_reuse = True
    detector.verifier = MultiFrameVerifier()
    detector.verifier.update(seen(HAND)["hand_cards"])
    detector.detect_controls = lambda _: pytest.fail("手牌區不同不得沿用")
    frames = iter(np.full((100, 400, 3), i, np.uint8) for i in range(len(hands)))
    observer.capture_fn = frames.__next__
    probes = []

    def match(frame):
        """把額外擷取的灰色假桌面當成短暫的流局訊號。"""
        if frame[0, 0, 0] != 99:
            return False
        probes.append(1)
        if case == "pause":
            runner.controller.pause()
            runner.controller.resume()
        return True

    def detect(frame, **kwargs):
        """用真實多幀檢查產生張數驟降。"""
        i = int(frame[0, 0, 0])
        state = seen(hands[i], turn=i == 0)
        state["verification"] = detector.verifier.update(state["hand_cards"])
        state["validity"] = detector.verifier.validate_state(state["hand_cards"])
        return state

    detector.detect_full_state = detect
    observer.vision.draw_check = match
    runner.controller.capture = lambda: np.full((100, 400, 3), 99, np.uint8)
    summary = runner.run()
    step, = runner.records
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    assert summary.finished == (case == "draw")
    assert step.success == (case == "normal")
    assert len(probes) == int(case != "normal")
    if case == "draw":
        assert step.error == "DISCARD_UNCONFIRMED" and summary.interventions == 0
