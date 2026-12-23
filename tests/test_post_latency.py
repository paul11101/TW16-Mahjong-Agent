"""出牌核對與每局擷取資源的離線測試，不呼叫真人桌。"""
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.capture import CaptureRegion, ScreenCapture
from src.control.vision_adapter import DetectorVision
from src.perception import detector as module
from src.perception.verifier import MultiFrameVerifier
from tests.test_vision_turns import HAND, cards


def test_session(monkeypatch):
    """全窗與小區域分開配置，每次讀新圖，移動、例外及跨執行緒不沿用舊幀。"""
    sessions = []

    class Backend:
        """模擬同一個後端重複使用緩衝區。"""
        def __enter__(self):
            self.history = []
            self.closed = False
            sessions.append(self)
            return self

        def grab(self, target):
            """每次擷取寫入不同像素。"""
            assert not self.closed
            self.history.append(target)
            return np.full((target["height"], target["width"], 4), len(self.history), np.uint8)

        def __exit__(self, *args):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=Backend))
    capture = ScreenCapture(region=CaptureRegion(3, 5, 40, 20))
    with pytest.raises(RuntimeError, match="exit"):
        with capture.reuse_backend():
            first = capture.grab()
            capture.grab_roi((1, 2, 10, 11))
            capture.region = CaptureRegion(13, 15, 40, 20)
            second = capture.grab()
            capture.grab_roi((2, 3, 11, 12))
            assert np.all(first == 1) and np.all(second == 2)
            assert len(sessions) == 2
            assert [s["left"] for s in sessions[0].history] == [3, 13]
            assert [s["top"] for s in sessions[1].history] == [7, 18]
            with ThreadPoolExecutor(1) as pool:
                pool.submit(capture.grab).result()
            assert len(sessions) == 3 and sessions[2].closed
            raise RuntimeError("exit")
    assert all(s.closed for s in sessions)
    capture.grab()
    assert len(sessions) == 4 and sessions[-1].closed


def test_custom_backend(monkeypatch):
    """自訂擷取函式不初始化 MSS。"""
    monkeypatch.setitem(sys.modules, "mss", None)
    capture = ScreenCapture(grab_fn=lambda r: np.ones((8, 9, 3), np.uint8))
    with capture.reuse_backend():
        assert capture.grab().shape == (8, 9, 3)


@pytest.mark.parametrize("mode", ["window", "ordinary", "disabled", "shadow", "secondary"])
def test_observation(monkeypatch, mode):
    """只有已啟用的出牌核對能省略花牌。手牌歷史仍分兩幀，舊入口仍有花牌。"""
    calls = []
    detector = module.MahjongDetector.__new__(module.MahjongDetector)
    detector.base_height, detector.base_scale = 100., .4
    detector.templates = {"0": None, "34": None}
    detector.default_threshold, detector.small_templates_gray = .6, {}
    detector.verifier = MultiFrameVerifier()

    def controls(image):
        """模擬新幀不同的回合燈。"""
        return dict(is_my_turn=bool(image[0, 0, 0]), is_animating=False, active_animations=[],
                    action_buttons=[], in_settlement=False)

    def match(image, roi, small, original, keys, *args, **kwargs):
        """保留正式流程，只替換影像比對。"""
        calls.append(tuple(keys))
        return cards([34]) if keys == ["34"] else cards(HAND[:-1])

    detector.detect_controls = controls
    monkeypatch.setattr(module, "match_templates_in_crop", match)
    vision = DetectorVision(detector, scan_buttons=mode == "secondary")
    vision.discard_only = mode != "disabled"
    if mode == "shadow":
        vision.shadow_buffer = []
    if mode != "ordinary":
        vision.discard_window = SimpleNamespace(previous_row=None, expected_row={}, frame_checks=[],
                                                check=SimpleNamespace(minimum=.6))
    for i in range(2):
        frame = np.full((100, 400, 3), i, np.uint8)
        result, _ = vision.detect_for_observation(frame)
        assert result["is_my_turn"] == bool(i)
        assert result["verification"]["is_stable"] == bool(i)
        assert len(detector.verifier.history) == i + 1
        assert len(result["hand_cards"]) == 16
        if mode == "window":
            assert "flower_cards" not in result
            assert vision.discard_window.frame_checks[-1]["flower_scan"] is False
        else:
            assert result["flower_cards"] == cards([34])
    assert calls.count(("34",)) == (0 if mode == "window" else 2)
    assert len(vision.detect(frame)["flower_cards"]) == 1
