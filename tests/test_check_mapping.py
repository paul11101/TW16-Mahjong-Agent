"""驗證座標診斷沿用實機視覺轉接，並保留 DOM 乾跑行為。"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.capture import CaptureRegion
from src.perception import detector
from test_interface import check_mapping
from test_interface.agent_runner import SEAT, make_fake_game_state


@pytest.mark.parametrize("vision, has_detections", [
    (False, False),
    (True, True),
    (True, False),
])
def test_check_mapping(monkeypatch, tmp_path, capsys, vision, has_detections):
    hand = sorted(make_fake_game_state("mapping").players[SEAT].hand)
    layout = {
        "dpr": 2.0,
        "tiles": [
            {"tile": tile, "seat": SEAT, "zone": "hand", "x": 6 + i * 10, "y": 30, "w": 8, "h": 12}
            for i, tile in enumerate(hand)
        ],
    }
    region = CaptureRegion(40, 70, 400, 120)
    frame = np.zeros((region.height, region.width, 3), dtype=np.uint8)
    session = SimpleNamespace(region=region, frame=frame, width=region.width, height=region.height)
    calls = []

    class FakeDetector:
        """回傳正規化座標，讓實際 DetectorVision 負責換回截圖像素。"""

        base_height = 240

        def detect_full_state(self, image, scan_secondary_rois=False):
            calls.append((image.shape, scan_secondary_rois))
            cards = [
                {"name": str(tile), "bbox": (24 + i * 40, 120, 32, 48), "confidence": 0.95}
                for i, tile in enumerate(hand)
            ] if has_detections else []
            if has_detections:
                cards.extend([
                    {"name": "7", "bbox": (740, 120, 32, 48), "confidence": 0.95, "low_confidence": True},
                    {"name": "8", "bbox": (760, 120, 32, 48), "confidence": 0.55},
                ])
            return {"hand_cards": cards, "verification": {"is_stable": False}}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(detector, "MahjongDetector", FakeDetector)
    monkeypatch.setattr(check_mapping, "open_session", lambda _: session)
    monkeypatch.setattr(check_mapping, "fetch_layout", lambda _: layout)
    args = ["check_mapping", "--offset-x", "0", "--offset-y", "0"]
    monkeypatch.setattr(sys, "argv", args + (["--vision"] if vision else []))

    assert check_mapping.main() == 0

    output = capsys.readouterr().out
    assert "frame 座標：(20, 72)" in output
    assert "螢幕座標：(60, 142)" in output
    assert (tmp_path / check_mapping.DEBUG_PATH).is_file()
    assert not (tmp_path / "data/processed/hand_roi_debug.png").exists()
    if vision:
        assert calls == [((240, 800, 3), False)]
        if has_detections:
            assert "視覺 vs DOM：偵測 17 張，一致，最大誤差 0.0px" in output
        else:
            assert "視覺 vs DOM：偵測 0 張，17 項不一致" in output
    else:
        assert calls == []
        assert "視覺 vs DOM" not in output
