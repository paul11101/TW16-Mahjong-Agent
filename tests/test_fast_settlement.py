"""W13 第八批：驗證結算複核、回合箭頭重疊及啟動分段。"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.control.model_adapter import build_policy
from src.control.vision_adapter import _changed_controls
from src.perception.detector import MahjongDetector
from test_interface.run_real_loop import wait_for_settlement, discard_cache_summary
from tests.helpers import FakeClock


@pytest.mark.parametrize("other", [None, (350, 345), (540, 1100), (700, 200), (455, 543), (455, 751)])
def test_arrow_overlap(other):
    """箭頭在三區交集上下移動；框外一像素變動也不能當成只有箭頭。"""
    det = MahjongDetector.__new__(MahjongDetector)
    before = np.zeros((720, 1296, 3), np.uint8)
    after = before.copy()
    for image, y in ((before, 445), (after, 451)):
        cv2.fillConvexPoly(image, np.array([[629, y], [667, y], [648, y + 24]]), (245, 160, 5))
    # 箭頭區橫向為 [544, 751)，額外檢查左右相鄰像素。
    if other:
        after[other] = 1
    info = {}
    changed = _changed_controls(det, before, after, 720, info)
    assert {"animation", "buttons", "arrow"} <= set(changed)
    assert info["arrow_only"] is (other is None)
    if not other:
        assert info["blue_arrow"]
        checks = [{}, dict(info, row="hit", changed_regions=changed)]
        assert "見藍箭頭 1" in discard_cache_summary([SimpleNamespace(detail={"frame_checks":checks})])


@pytest.mark.parametrize("case", ["end", "draw", "single", "interrupted", "late", "animation"])
def test_end_budget(case):
    """沿用第八批的 2281 ms 餘額，測試獨立結算幀與晚到的結果。"""
    clock = FakeClock()
    calls, events = [], []
    def signals(image, **kwargs):
        """模擬不需要操作按鈕的結算讀取。"""
        calls.append(1)
        clock.sleep(1.9 if case == "late" and len(calls) == 3 else .32)
        return False, (len(calls) == 2 if case in ("single", "animation") else len(calls) >= 2)

    animation = "anim_round_draw" if case == "draw" else "anim_hu"
    detector = SimpleNamespace(prepare_controls=lambda image: .4,
                               detect_control_animation=lambda *args: (True, [animation]),
                               detect_turn_and_settlement=signals,
                               detect_controls=lambda _: pytest.fail("不應比對操作按鈕"))
    vision = SimpleNamespace(detector=detector, base_height=100)
    ctrl = SimpleNamespace(observation_current=True, capture=lambda: np.zeros((100, 400, 3), np.uint8))
    result = wait_for_settlement(ctrl, vision, lambda: case != "interrupted" or len(calls) < 3,
                                 (100, 400), lambda event, **kw: events.append(kw),
                                 timeout=2.281, clock=clock, sleep=clock.sleep)
    assert (result is not None) == (case in ("end", "draw"))
    if case == "end":
        assert len(calls) == 3 and events[-1]["reason"] == "settlement"
    if case == "draw":
        assert len(calls) == 1 and events[-1]["reason"] == "round_draw"


def test_model_startup(tmp_path):
    """用小型本機模型確認載入、暖機與雜湊都有量測。"""
    torch = pytest.importorskip("torch")
    model = torch.jit.trace(torch.nn.Linear(555, 125), torch.zeros(1, 555))
    path = tmp_path / "tiny.pt"
    model.save(str(path))
    policy = build_policy("model", checkpoint=path)
    assert set(policy.startup_ms) == {"torch_import", "checkpoint", "sha256", "warmup"}
    assert all(ms >= 0 for ms in policy.startup_ms.values())
