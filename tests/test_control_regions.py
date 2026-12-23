"""W13 重拍逐區比對：合成畫面，不連接真人桌。"""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.vision_adapter import ConfirmedMeldFrame, DetectorVision
from src.perception.detector import MahjongDetector
from src.perception.verifier import MultiFrameVerifier
from test_interface.run_real_loop import discard_cache_summary
from tests.test_discard_check import seen
from tests.test_vision_turns import HAND
from tests.test_w13_hand_reuse import controls


class Probe(MahjongDetector):
    """使用正式控制區邊界，記錄各模板入口並模擬新提示。"""
    def __init__(self, mode):
        self.base_height = 100
        self.verifier = MultiFrameVerifier()
        self.mode = mode
        self.calls = []

    def prepare_controls(self, image):
        """不需要實體模板。"""
        return 1

    def detect_control_animation(self, image, current_scale):
        """模擬動畫。"""
        self.calls.append("animation")
        return (True, ["win"]) if self.mode == "win" else (False, [])

    def detect_control_buttons(self, image, current_scale):
        """模擬槓按鈕。"""
        self.calls.append("buttons")
        return [{"name": "btn_gang", "confidence": .98}] if self.mode == "kong" else []

    def detect_turn_and_settlement(self, image, current_scale, *, kong_prompt):
        """確認回合燈和結算一起驗證。"""
        self.calls.append("turn")
        return self.mode == "turn", self.mode == "over"


def pair(mode=None):
    """建立可信等待首幀與重拍候選。"""
    detector = Probe(mode)
    vision = DetectorVision(detector)
    vision.hand_reuse = vision.reuse_discard_controls = True
    state = seen(HAND[:-1], stable=False)
    state.update(controls(False))
    for card in state["hand_cards"]:
        card["bbox"] = (card["bbox"][0], 76, 15, 17)
    detector.verifier.update(state["hand_cards"])
    frame = np.zeros((100, 400, 3), np.uint8)
    return vision, ConfirmedMeldFrame(frame, state, 1., .6), frame.copy()


@pytest.mark.parametrize("point,regions,calls", [
    ((15, 6), [], []),
    ((30, 100), ["animation"], ["animation"]),
    ((45, 379), ["buttons"], ["buttons"]),
    ((62, 180), ["animation", "buttons", "arrow"], ["animation", "buttons", "turn"]),
    ((99, 391), ["settlement"], ["turn"]),
    ((99, 392), [], []),
    ((33, 300), [], []),
    ((46, 380), [], []),
    ((50, 200), ["animation", "buttons"], ["animation", "buttons"]),
])
def test_exact_inputs(point, regions, calls):
    """邊界、交集或單像素改變均依偵測器實際裁切範圍決定。"""
    vision, previous, frame = pair()
    frame[point] = 1
    info = {}
    result = vision.reuse_row(frame, previous, Counter(HAND[:-1]), waiting=True, info=info)
    assert result["verification"]["is_stable"] and len(vision.detector.verifier.history) == 2
    assert info["changed_regions"] == regions and vision.detector.calls == calls
    assert info["controls"] == ("full_hit" if not calls else "refresh" if len(calls) == 3 else "partial_hit")


@pytest.mark.parametrize("mode,point,reason", [
    ("win", (33, 120), "new_prompt_or_transition"),
    ("kong", (47, 360), "new_prompt_or_transition"),
    ("turn", (62, 180), "new_prompt_or_transition"),
    ("over", (98, 20), "new_prompt_or_transition"),
    ("hand", (80, 2), "row_pixels_changed"),
    ("wrong", (15, 6), "unexpected_hand"),
    ("low", (15, 6), "untrusted_hand"),
])
def test_fallback(mode, point, reason):
    """回退前不更新驗證歷史，不得把同一幀計兩次。"""
    vision, previous, frame = pair(mode)
    frame[point] = 1
    if mode == "low":
        previous.state["hand_cards"][0]["low_confidence"] = True
    expected = Counter(HAND[1:] if mode == "wrong" else HAND[:-1])
    info = {}
    assert vision.reuse_row(frame, previous, expected, waiting=True, info=info) is None
    assert info["row"] == reason and len(vision.detector.verifier.history) == 1


def test_summary():
    """排除首幀與未採用的候選。"""
    frames = [{"row": "no_previous"}, {"row": "hit", "controls": "partial_hit",
               "changed_regions": ["animation"]}, {"row": "row_pixels_changed"}]
    text = discard_cache_summary([SimpleNamespace(detail={"frame_checks": frames})])
    assert "重拍 2 幀" in text and "部分沿用 1" in text
    assert "animation" in text and "row_pixels_changed" in text and "no_previous" not in text
    assert discard_cache_summary([]) is None
