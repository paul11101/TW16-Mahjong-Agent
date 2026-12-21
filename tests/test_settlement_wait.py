"""真人桌終局過渡：假時鐘、假滑鼠及既有結算模板離線驗收。"""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.control.game_runner import PHASE_MY_TURN, PHASE_WAITING
from src.control.vision_adapter import DetectorVision
from src.perception.detector import MahjongDetector
from test_interface import run_real_loop as loop
from tests.helpers import FakeClock
from tests.test_game_runner import make, result, seq, snap
from tests.test_real_loop import setup_loop
from tests.test_vision_turns import S16

SHAPE = (100, 400)


def probe(states, *, current=lambda: True, capture=None, timeout=1.0):
    """以固定間隔提供控制區資料，完全不呼叫手牌或決策。"""
    clock = FakeClock()
    events = []
    ctrl = SimpleNamespace(observation_current=True,
                           capture=capture or (lambda: np.zeros((*SHAPE, 3), np.uint8)))
    read = seq(states)

    def controls(frame):
        """模擬讀取控制區時失效的畫面。"""
        state = read()
        if state == "interrupt":
            ctrl.observation_current = False
            return {"in_settlement": True}
        if state == "late":
            clock.sleep(timeout)
            return {"in_settlement": True}
        return state

    vision = SimpleNamespace(base_height=100, detector=SimpleNamespace(detect_controls=controls))
    frame = loop.wait_for_settlement(ctrl, vision, current, SHAPE,
                                     lambda kind, **kw: events.append((kind, kw)),
                                     timeout=timeout, clock=clock, sleep=clock.sleep)
    return frame, events, clock()


END = {"in_settlement": True}


@pytest.mark.parametrize("animation", ["anim_hu", "anim_zimo", "anim_ting", "anim_chi", "anim_peng"])
def test_animation_alone_cannot_end(animation):
    """胡、自摸、聽牌及普通動畫都不能單獨計為完成。"""
    frame, events, elapsed = probe([{"active_animations": [animation]}])
    assert frame is None and events[-1][1]["reason"] == "timeout" and elapsed == 1
    assert events[0][1]["win_animation"] == (animation in ("anim_hu", "anim_zimo"))


@pytest.mark.parametrize("states,reason", [
    ([{"active_animations": ["anim_hu"]}, END, END], "settlement"),
    ([{"active_animations": ["anim_zimo"]}, END, END], "settlement"),
    ([{"active_animations": ["anim_round_draw"]}], "round_draw"),
    ([END, {}, END, {}], "timeout"), ([END, "interrupt"], "interrupted"),
    ([END, "late"], "timeout"), ([{"is_my_turn": True, "action_buttons": ["btn_hu"]}], "timeout"),
])
def test_fresh_evidence(states, reason):
    """連續證據、逾時、停止與普通提示。"""
    frame, events, _ = probe(states)
    assert events[-1][1]["reason"] == reason
    assert (frame is not None) == (reason in ("settlement", "round_draw"))


@pytest.mark.parametrize("bad", [None, np.zeros((99, 400, 3), np.uint8)])
def test_capture_missing_or_wrong_size(bad):
    """擷取失敗或縮放不能確認。"""
    frame, events, _ = probe([END], capture=lambda: bad)
    assert frame is None and len(events) == 1
    assert events[0][1]["reason"] == ("capture_failed" if bad is None else "size_changed")


def test_focus_loss():
    """第二次擷取途中移動或失焦，不可用舊座標判定終局。"""
    frame, events, _ = probe([END], current=seq([True]*4 + [False]))
    assert frame is None and events[-1][1]["reason"] == "interrupted"


@pytest.mark.parametrize("case", ["end", "timeout", "stop", "error", "pause_resume"])
def test_runner_after_discard(case):
    """最後一步成功後三次觀察失敗，過渡期間零重送，停止或跨代次不得誤報成功。"""
    actions, calls = [], []
    steps = iter([snap(PHASE_MY_TURN, "discard"), None, None, None])
    def observations():
        """快速暫停恢復後應重新觀察，不能接受前一代的成功結果。"""
        if calls:
            controller.stop()
            return None
        return next(steps)

    def turn(snapshot):
        """僅允許原本的成功步。"""
        actions.append(snapshot)
        return result(action="discard_9")

    def check():
        """模擬終局、失敗及操作中斷。"""
        calls.append(1)
        if case == "stop":
            controller.stop()
        if case == "pause_resume":
            controller.pause()
            controller.resume()
        if case == "error":
            raise RuntimeError("test")
        return case != "timeout"

    runner, controller = make(observations, turn, observe_failure_probe=check)
    summary = runner.run()
    assert len(actions) == len(calls) == summary.completed == 1
    assert summary.finished == (case == "end")
    if case in ("timeout", "error"):
        assert summary.error_codes == {"OBSERVE_FAILED": 1} and summary.interventions == 1
    else:
        assert summary.reason == ("game_over" if case == "end" else "stopped")
        assert not summary.error_codes and summary.interventions == 0


def test_no_probe_for_normal_recovery():
    """短暫掉幀後恢復時重設計數，不增加探測。"""
    checks = []
    runner, _ = make(seq([None, None, snap(PHASE_WAITING), None, snap("over")]),
                     lambda _: result(), observe_failure_probe=lambda: checks.append(1))
    assert runner.run().finished and not checks


@pytest.mark.parametrize("reuse", [True, False])
def test_real_entry(monkeypatch, tmp_path, reuse):
    """正式入口在連續三次失敗後寫出三張失敗圖與結算證據，手牌不再重辨。"""
    options = ["--hand-reuse"] if reuse else []
    points = setup_loop(monkeypatch, tmp_path, [S16], "--poll", "0.005", "--pause-timeout", "0.01", *options)
    calls = []
    weak = dict(S16, validity={"need_recap": True, "reasons": ["low"]})
    unstable = dict(S16, verification={"is_stable": False})
    read = seq([S16, weak, unstable, weak])
    controls = seq([{"active_animations": ["anim_hu"]}, END, END])

    def detect(self, frame, **kwargs):
        """首張先結束啟動緩衝，其後只應完整辨識三張。"""
        calls.append(1)
        return read()

    monkeypatch.setattr(loop.MahjongDetector, "detect_full_state", detect)
    monkeypatch.setattr(loop.MahjongDetector, "detect_controls", lambda self, frame: controls(), raising=False)
    assert loop.main() == 0
    assert not points and len(calls) == 4
    summary = json.loads(next(tmp_path.glob("*.game.json")).read_text(encoding="utf8"))["summary"]
    assert summary["finished"] and summary["reason"] == "game_over" and not summary["interventions"]
    rows = [json.loads(line)["payload"] for line in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf8").splitlines()]
    failed = [r for r in rows if r.get("kind") == "observe_failure"]
    assert [r["reason"] for r in failed] == ["invalid_hand", "unstable", "invalid_hand"]
    assert all((tmp_path / r["image"]).exists() for r in failed)
    assert len(list(tmp_path.glob("*_observe_1_end.png"))) == 1
    assert not list(tmp_path.glob("*_pause_*.png"))


@pytest.mark.needs_data
@pytest.mark.parametrize("index", [2, 4])
def test_saved_settlement(index):
    """同一張既有結算圖重播兩次，只驗證模板接線與穩定路徑。"""
    path = Path(f"data/raw/test_{index:02d}.png")
    if not path.exists() or not Path("data/samples/settlement_leave.png").exists():
        pytest.skip("需要本機結算圖與桌面模板")
    image = cv2.imread(str(path))
    vision = DetectorVision(MahjongDetector())
    ctrl = SimpleNamespace(observation_current=True, capture=lambda: image.copy())
    clock = FakeClock()
    events = []
    end = loop.wait_for_settlement(ctrl, vision, lambda: True, image.shape[:2],
                                   lambda kind, **kw: events.append(kw), clock=clock, sleep=clock.sleep)
    assert end is not None and events[-1] == {"reason": "settlement", "polls": 2}
    assert not vision.detector.verifier.history

def test_unconfirmed_transition_pauses(monkeypatch, tmp_path):
    """胡牌動畫後僅一幀疑似結算，之後漏判，應保存故障圖並暫停。"""
    points = setup_loop(monkeypatch, tmp_path, [S16], "--poll", "0.005", "--pause-timeout", "0.01",
                        "--hand-reuse")
    bad = dict(S16, validity={"need_recap": True, "reasons": ["uncertain"]})
    states = seq([S16, bad])
    controls = seq([{"active_animations": ["anim_hu"]}, END, {}, {}])
    clock = FakeClock()
    wait = loop.wait_for_settlement

    def fast_wait(*args):
        """只替換時鐘，走正式收尾邏輯。"""
        return wait(*args, timeout=1, clock=clock, sleep=clock.sleep)

    monkeypatch.setattr(loop, "wait_for_settlement", fast_wait)
    monkeypatch.setattr(loop.MahjongDetector, "detect_full_state", lambda *a, **kw: states())
    monkeypatch.setattr(loop.MahjongDetector, "detect_controls", lambda *a: controls(), raising=False)
    assert loop.main() == 1
    summary = json.loads(next(tmp_path.glob("*.game.json")).read_text(encoding="utf8"))["summary"]
    assert not points and not summary["finished"] and summary["reason"] == "pause_timeout"
    assert summary["error_codes"] == {"OBSERVE_FAILED": 1}
    assert len(list(tmp_path.glob("*_observe_1_*.png"))) == 3
    assert len(list(tmp_path.glob("*_pause_1_OBSERVE_FAILED.png"))) == 1
