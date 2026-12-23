"""W13 手牌重用與碰牌交叉核對，合成影像、假滑鼠及真實多幀驗證。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.common.schemas import ActionType
from src.control.hand_shadow import HandShadow
from src.control.vision_adapter import DetectorVision, VisionObserver
from src.control.vision_melds import ExpectedMeld, MeldVerifier
from src.perception.verifier import MultiFrameVerifier
from src.rules.game_state import Meld
from test_interface import run_real_loop
from tests.test_discard_check import seen
from tests.test_discard_pending import setup
from tests.test_real_loop import setup_loop
from tests.test_vision_turns import HAND, S16


def controls(turn):
    """建立未進入動畫的完整控制區。"""
    return dict(is_my_turn=turn, in_settlement=False, is_animating=False,
                active_animations=[], action_buttons=[])


@pytest.mark.parametrize("case", ["ok", "changed", "wrong", "low", "animation", "button", "disabled"])
def test_pending_row(case):
    """只在本次出牌的兩幀之間使用可信暗牌；不略過控制區與歷史更新。"""
    first = seen(HAND[:-1], stable=False, low=[0] if case == "low" else [])
    other = seen(HAND[1:] if case == "wrong" else HAND[:-1])
    runner, mouse, detector, _ = setup([seen(HAND, turn=True), first, other, other])
    vision = runner.observe_fn.__self__.vision
    vision.hand_reuse = case != "disabled"
    vision.hand_shadow = HandShadow()
    detector.verifier = MultiFrameVerifier()
    detector.verifier.update(first["hand_cards"])
    fresh = controls(False)
    if case == "animation":
        fresh["is_animating"] = True
    if case == "button":
        fresh["action_buttons"] = [{"name": "btn_pass"}]
    detector.detect_controls = lambda frame: fresh
    frames = [np.zeros((100, 400, 3), np.uint8) for _ in range(4)]
    if case in ("changed", "wrong"):
        frames[2][75, 10] = 1
    runner.observe_fn.__self__.capture_fn = iter(frames).__next__
    runner.run()
    step, = runner.records
    assert len(mouse.clicks) == 1 and vision.discard_window is None
    assert step.detail.get("hand_row_hits", 0) == int(case == "ok")
    if case == "ok":
        assert detector.calls == 2 and len(detector.verifier.history) == 2
        assert step.detail["hand_shadow"][1]["reason"] == "existing_cache"
    if case == "wrong":
        assert step.error == "DISCARD_MISMATCH"
    else:
        assert step.success


def layout(tiles, *, turn, weak=False):
    """畫出 64 像素牌框，讓換位置的牌面能獨立比對。"""
    state = seen(tiles, turn=turn)
    state.update(controls(turn))
    for i, card in enumerate(state["hand_cards"]):
        card["bbox"] = (8 + i * 68 + (136 if turn else 0), 100, 64, 80)
    if weak:
        state["hand_cards"][0].update(low_confidence=True, confidence=.79, margin=.022)
        state["validity"] = dict(is_valid=False, need_recap=True, reasons=["Low confidence detected in hand slots"])
    return state


@pytest.mark.parametrize("case", ["ok", "changed", "wrong", "weak", "other_warning", "second_low",
                                  "before_low", "blank", "not_turn", "animation", "button", "region",
                                  "pause", "reject_cache", "normal_cache", "handoff_changed", "handoff_pause", "focus", "recovered"])
def test_pong(case):
    """獨立兩幀、牌面圖案和手牌差必須一致，換幀及中斷不得延用。"""
    left = tuple(range(14))
    before = layout((*left, 17, 17), turn=False)
    after = layout(left, turn=True, weak=case != "normal_cache")
    if case == "before_low":
        before["hand_cards"][0]["low_confidence"] = True
    if case == "wrong":
        after["hand_cards"][1]["name"] = "30"
    if case == "weak":
        after["hand_cards"][0]["margin"] = .01
    if case == "second_low":
        after["hand_cards"][2]["low_confidence"] = True
    if case == "other_warning":
        after["validity"]["reasons"].append("other")
    if case == "not_turn":
        after["is_my_turn"] = False
    if case == "animation":
        after["is_animating"] = True
    if case == "button":
        after["action_buttons"] = [{"name": "btn_pass"}]
    source = np.zeros((200, 1100, 3), np.uint8)
    if case != "blank":
        source[100:180, 8:72] = np.random.default_rng(12).integers(0, 256, (80, 64, 3), dtype=np.uint8)
    a = np.roll(source, 136, axis=1)
    if case in ("reject_cache", "recovered"):
        a[110:170, 156:196] = 0
    b = a.copy()
    b[66, 240] = 1
    if case == "changed":
        b[130, 160] ^= 255
    if case == "recovered":
        b[130, 160] = 1
    ctrl = SimpleNamespace(is_running=True, pause_count=0, capture=iter([a, b, b]).__next__)
    history = MultiFrameVerifier()
    history.update(after["hand_cards"])
    calls = []

    def detect(frame, **kwargs):
        """記錄是否真的做第二次完整比對。"""
        calls.append(1)
        if case == "pause" and len(calls) == 2:
            ctrl.pause_count += 1
        if case == "recovered" and len(calls) > 1:
            return layout(left, turn=True)
        return after

    vision = DetectorVision(SimpleNamespace(base_height=200, detect_full_state=detect, verifier=history,
                                             detect_controls=lambda image: controls(True)))
    vision.hand_reuse = True
    expected = ExpectedMeld(Meld(meld_type=ActionType.PONG, tiles=[17]*3, from_player=3), left)
    verifier = MeldVerifier(expected, ctrl, vision, (1100, 200), 1, min_confidence=.6,
                            attempts=3 if case == "recovered" else 2, poll_interval=0, sleep=lambda _: None, clock=lambda: 0,
                            foreground_check=lambda: case != "focus", base_verifier=None, before_frame=source,
                            hand_before=(*left, 17, 17), proof_state=before, proof_region=lambda: case != "region")
    result = verifier.wait()
    if case == "recovered":
        assert result.verified and verifier.poll_details[1]["reason"] == "first_match"
        return
    assert result.verified == (case in ("ok", "normal_cache", "handoff_changed", "handoff_pause"))
    if case in ("normal_cache", "reject_cache"):
        assert len(calls) == 1 and verifier.poll_details[-1]["row_reused"]
    if result.verified and case != "normal_cache":
        assert len(calls) == 2 and after["hand_cards"][0]["low_confidence"]
        assert verifier.poll_details[-1]["reason"] == "confirmed_by_face"
        vision.remember_confirmed_meld(verifier.confirmed_frame)
        fresh = b.copy()
        if case == "handoff_changed":
            fresh[125, 210] = 2
        if case == "handoff_pause":
            ctrl.pause_count += 1
        snap = VisionObserver(lambda: fresh, vision, meld_count_fn=lambda: 1).snapshot()
        if case == "ok":
            assert snap.phase == "my_turn" and snap.detail["meld_hand_reused"]
        else:
            assert snap is None


@pytest.mark.parametrize("fail", [False, True])
def test_images(monkeypatch, tmp_path, fail):
    """主程式結束前完成寫檔，編碼或磁碟錯誤須有日誌。"""
    cancel = dict(S16, action_buttons=[{"name": "btn_pass", "bbox": (300, 40, 30, 20), "confidence": .95}])
    points = setup_loop(monkeypatch, tmp_path, [cancel, S16], "--max-steps", "1",
                        "--no-verify", "--hand-reuse", "--template-workers", "4")
    if fail:
        def broken(*args):
            """模擬磁碟寫入失敗。"""
            raise OSError("test error")
        monkeypatch.setattr(run_real_loop, "_save_image", broken)
    run_real_loop.main()
    text = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf8")
    assert len(points) == 1 and "vision_settings" in text
    assert ("debug_image_failed" if fail else "debug_image_saved") in text
    assert bool(list(tmp_path.glob("*_react_*.png"))) != fail


def test_pause_queue(monkeypatch, tmp_path):
    """暫停前後兩張圖都要完成，不可在停止後漏存或補點。"""
    points = setup_loop(monkeypatch, tmp_path, [seen(HAND, turn=True)], "--hand-reuse",
                        "--full-verify", "--verify-timeout", "0.01", "--grace", "0",
                        "--pause-timeout", "0.01", "--poll", "0.005")
    # 既有 setup_loop 的假辨識器只有全圖入口；穩定牌列重拍還會讀控制區。
    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_controls",
                        lambda self, image: controls(True), raising=False)
    assert run_real_loop.main() == 1
    assert len(points) == 2
    assert len(list(tmp_path.glob("*_pause_1_ACTION_TIMEOUT*.png"))) == 2
    assert next(tmp_path.glob("*.jsonl")).read_text(encoding="utf8").count("debug_image_saved") == 2
