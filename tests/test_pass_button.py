"""放大取消按鈕的取樣偏移、相似干擾與原尺寸回歸。"""
import cv2
import numpy as np
import pytest

from src.perception.detector import MahjongDetector


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    """用固定紋理讓位置偏移可重現，測試不依賴實機檔案。"""
    folder = tmp_path_factory.mktemp("pass")
    template = np.random.default_rng(0).integers(0, 256, (315, 320, 3), dtype=np.uint8)
    (folder / "btn_pass.png").write_bytes(cv2.imencode(".png", template)[1].tobytes())
    return MahjongDetector(str(folder))


def detect(detector, tile, x, y):
    """將圖樣放入深色背景，走正式控制項入口。"""
    frame = np.zeros((1980, 3550, 3), dtype=np.uint8)
    h, w = tile.shape[:2]
    frame[y:y+h, x:x+w] = tile
    return detector.detect_controls(frame)["action_buttons"]


@pytest.mark.parametrize("dx", range(5))
@pytest.mark.parametrize("dy", range(5))
def test_pass_sampling_offsets(detector, dx, dy):
    """縮為 0.4 倍每五個像素循環一次，涵蓋兩軸所有取樣位置。"""
    x, y = 2742 + dx, 1137 + dy
    tile = cv2.resize(detector.templates["btn_pass"], (352, 346))
    button, = detect(detector, tile, x, y)
    bx, by, w, h = button["bbox"]
    assert (w, h) == (352, 346) and abs(bx - x) <= 3 and abs(by - y) <= 3
    assert button["confidence"] >= .75 and not button["low_confidence"]


def test_pass_near_miss(detector):
    """相同的低頻輪廓不代表原解析度紋理也一致。"""
    tile = cv2.resize(detector.templates["btn_pass"], (352, 346))
    blurred = cv2.GaussianBlur(tile, (11, 11), 2)
    assert detect(detector, blurred, 2744, 1138) == []


def test_normal_pass_unchanged(detector):
    """原尺寸命中時仍保留原框，避免多報一顆按鈕。"""
    button, = detect(detector, detector.templates["btn_pass"], 2745, 1141)
    assert button["bbox"] == (2745, 1141, 320, 315)

