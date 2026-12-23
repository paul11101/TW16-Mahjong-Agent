"""桌面擷取、背景門檻及原圖槓補查的等價性測試，不操作真人桌。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.capture import ScreenCapture, CaptureRegion
from src.control.vision_adapter import DetectorVision
from src.perception.detector import MahjongDetector


@pytest.mark.parametrize("roi", [False, True])
def test_bgra(roi):
    """全圖與局部都必須保留 BGR 數值，並與後端緩衝區分離。"""
    raw = np.arange(4 * 5 * 4, dtype=np.uint8).reshape(4, 5, 4)
    capture = ScreenCapture(region=CaptureRegion(0, 0, 5, 4), grab_fn=lambda _: raw)
    image = capture.grab_roi((0, 0, 5, 4)) if roi else capture.grab()
    assert image.flags.c_contiguous
    assert not np.shares_memory(raw, image)
    np.testing.assert_array_equal(image, raw[:, :, :3])


@pytest.mark.parametrize("gap", [0, 29, 30, 31, 255])
@pytest.mark.parametrize("channels", [1, 3])
def test_background(gap, channels):
    """驗證門檻兩側、恰好 15 及非連續區域。"""
    frame = np.zeros((16, 24, channels), np.uint8)
    frame[::2] = gap
    crop = frame[:, 2:18]
    if channels == 1:
        crop = crop[:, :, 0]
    assert MahjongDetector._smooth_background(crop) == (np.std(crop) < 15.)


def test_color_background():
    """三色各自為常數仍可能有足夠的合併標準差。"""
    frame = np.full((17, 30, 3), (0, 10, 200), np.uint8)
    assert not MahjongDetector._smooth_background(frame)


def test_native_only(monkeypatch):
    """原圖補查保留反向縮放比例，不能重建模板或略過槓按鈕。"""
    detector = MahjongDetector.__new__(MahjongDetector)
    detector.cached_scale = detector.base_scale = .4
    detector.base_height = 200
    detector.templates = {}
    calls = []

    def buttons(image, scale):
        """記錄使用的原始尺寸與按鈕比例。"""
        calls.append((image.shape, scale))
        return [dict(name="btn_gang", bbox=(10, 20, 30, 40), confidence=.98)]

    monkeypatch.setattr(detector, "detect_control_buttons", buttons)
    monkeypatch.setattr(detector, "detect_controls", lambda _: pytest.fail("重算整組控制區"))
    vision = DetectorVision(detector, scan_reaction_target=True)
    image = np.zeros((100, 160, 3), np.uint8)
    result = vision._finish_detection(image, None, .5, dict(is_my_turn=True, action_buttons=[]), False)
    assert calls == [(image.shape, .8)]
    assert result["action_buttons"][0]["bbox"] == (20, 40, 60, 80)
    assert detector.cached_scale == .4


def test_legacy_controls():
    """相容只有 detect_controls 的測試或舊辨識器。"""
    native = dict(name="btn_gang", bbox=(10, 20, 30, 40), confidence=.98)
    detector = SimpleNamespace(base_height=200, detect_controls=lambda _: {"action_buttons": [native]})
    vision = DetectorVision(detector, scan_reaction_target=True)
    result = vision._finish_detection(None, None, .5, dict(is_my_turn=True, action_buttons=[]), False)
    assert result["action_buttons"][0]["name"] == "btn_gang"
