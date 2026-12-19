"""以合成畫面和假滑鼠測試純截圖模式的反應辨識、點擊及逾時診斷。"""

import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.control.capture import CaptureRegion, ScreenCapture
from src.perception.detector import MahjongDetector
from src.strategy.interfaces import Decision
from test_interface import live_common, run_real_loop
from tests.test_vision_turns import HAND, S16, S17, state


def test_detects_larger_cancel_button(tmp_path):
    """較大的取消圖樣應以正確位置回傳，只有背景時則無按鈕。"""
    template = np.random.default_rng(0).integers(0, 256, (315, 320, 3), dtype=np.uint8)
    (tmp_path / "btn_pass.png").write_bytes(cv2.imencode(".png", template)[1].tobytes())
    detector = MahjongDetector(template_dir=str(tmp_path))
    frame = np.zeros((1980, 3550, 3), dtype=np.uint8)
    assert detector.detect_full_state(frame)["action_buttons"] == []

    enlarged = cv2.resize(template, (352, 346))
    frame[1138:1484, 2744:3096] = enlarged
    controls = detector.detect_controls(frame)
    state = detector.detect_full_state(frame)
    assert controls == {key: state[key] for key in controls}
    (button,) = controls["action_buttons"]
    x, y, width, height = button["bbox"]
    assert button["name"] == "btn_pass"
    assert abs(x - 2744) <= 3 and abs(y - 1138) <= 3
    assert (width, height) == (352, 346)


def setup_loop(monkeypatch, tmp_path, states, *args):
    """接好 runner 的假視窗與滑鼠，依實際滑鼠點擊次數提供辨識結果。"""
    points = []
    region = CaptureRegion(5, 7, 400, 100)
    frame = np.zeros((region.height, region.width, 3), dtype=np.uint8)
    session = live_common.LiveSession(
        locator=SimpleNamespace(is_foreground=lambda: True, locate=lambda: region),
        capturer=ScreenCapture(region=region, grab_fn=lambda _: frame),
        region=region,
        frame=frame,
    )

    class FakeMouse:
        """記錄每一次送到滑鼠的座標。"""

        def __init__(self, **kwargs):
            pass

        def warmup(self):
            pass

        def click(self, x, y):
            points.append((x, y))

    class FakeDetector:
        """依已點擊次數切換 runner 讀到的牌桌狀態。"""

        base_height = 100

        def __init__(self, **kwargs):
            pass

        def detect_full_state(self, frame, scan_secondary_rois=False):
            return states[min(len(points), len(states) - 1)]

    monkeypatch.setattr(live_common, "MouseController", FakeMouse)
    monkeypatch.setattr(run_real_loop, "MouseController", FakeMouse, raising=False)
    monkeypatch.setattr(run_real_loop, "MahjongDetector", FakeDetector)
    monkeypatch.setattr(run_real_loop, "open_session", lambda _: session)
    monkeypatch.setattr(sys, "argv", [
        "run_real_loop", "--log-dir", str(tmp_path), "--no-hotkeys", "--click-gap", "0", *args,
    ])
    return points


def test_reaction_click_is_single_and_discard_still_double_clicks(monkeypatch, tmp_path):
    cancel = {**S16, "action_buttons": [
        {"name": "btn_pass", "bbox": (300, 40, 30, 20), "confidence": 0.95},
    ]}
    points = setup_loop(
        monkeypatch, tmp_path, [cancel, S17], "--max-steps", "2", "--no-verify",
    )
    run_real_loop.main()

    cancel_point, discard_first, discard_second = points
    assert cancel_point == (320, 57)
    assert discard_first == discard_second and discard_first[1] == 82


def test_timeout_saves_before_and_after_images(monkeypatch, tmp_path):
    points = setup_loop(
        monkeypatch, tmp_path, [S17], "--max-steps", "5", "--full-verify",
        "--verify-timeout", "0.01", "--grace", "0", "--pause-timeout", "0.01", "--poll", "0.005",
    )
    assert run_real_loop.main() == 1
    assert len(points) == 2

    (before,) = tmp_path.glob("*_ACTION_TIMEOUT_before.png")
    (after,) = tmp_path.glob("*_ACTION_TIMEOUT.png")
    decode = cv2.IMREAD_COLOR
    before_image = cv2.imdecode(np.frombuffer(before.read_bytes(), dtype=np.uint8), decode)
    after_image = cv2.imdecode(np.frombuffer(after.read_bytes(), dtype=np.uint8), decode)
    assert before_image.shape == after_image.shape == (100, 400, 3)
    assert not before_image.any() and after_image.any()


@pytest.mark.parametrize("case", [
    "expected", "paired", "paired_next_turn", "paired_hand_changed",
    "different_tile", "still_own_turn", "unstable", "low_confidence",
])
def test_discard_timeout_confirms_only_the_expected_hand(monkeypatch, tmp_path, case):
    """點擊附近未變時，只接受已交出回合且恰好少一張目標牌的穩定畫面。"""
    before = state(HAND[:-1] + [0])
    remaining = HAND[:-1] if case != "different_tile" else [0, *HAND[2:-1], 0]
    after = {
        **state(remaining, turn=case == "still_own_turn", low={0} if case == "low_confidence" else ()),
        "validity": {"is_valid": True},
        "verification": {"is_stable": case not in {"unstable", "paired", "paired_next_turn", "paired_hand_changed"}},
    }
    points = setup_loop(
        monkeypatch, tmp_path, [before, before, after], "--max-steps", "1", "--full-verify",
        "--verify-timeout", "0.01", "--grace", "0", "--pause-timeout", "0.01", "--poll", "0.005",
    )

    def decide(observation, legal):
        """固定選擇最左側與摸牌位置都存在的一萬。"""
        action = next(action for action in legal if action.tile == 0)
        return Decision(action, 1.0, "discard the duplicate")

    monkeypatch.setattr(run_real_loop, "ActionPolicy", lambda **_: SimpleNamespace(decide=decide))
    detect_state = run_real_loop.MahjongDetector.detect_full_state
    post_click_reads = 0

    def detect(self, frame, scan_secondary_rois=False):
        """讓第一張出牌後的新圖等待多幀確認。"""
        nonlocal post_click_reads
        data = detect_state(self, frame, scan_secondary_rois)
        if len(points) == 2:
            post_click_reads += 1
            if case == "expected":
                return {**data, "verification": {"is_stable": post_click_reads >= 2}}
        return data

    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_full_state", detect)
    if case.startswith("paired"):
        def controls(self, frame):
            """第二幀獨立回報回合狀態，測到重新輪到自己時不得沿用。"""
            return {"is_my_turn": case == "paired_next_turn", "is_animating": False, "in_settlement": False}
        monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_controls", controls, raising=False)
    if case == "paired_hand_changed":
        grab = live_common.AgentController.capture
        post_click_captures = 0

        def capture(self):
            """在點擊區外、手牌列最右側交替顯示變化。"""
            nonlocal post_click_captures
            frame = grab(self)
            if len(points) == 2:
                post_click_captures += 1
                if post_click_captures % 2 == 0:
                    frame = frame.copy()
                    frame[75, -1] = 255
            return frame

        monkeypatch.setattr(live_common.AgentController, "capture", capture)

    assert run_real_loop.main() == 1
    assert points == [(22, 82), (22, 82)], points

    (record_path,) = tmp_path.glob("*.game.json")
    game = json.loads(record_path.read_text(encoding="utf-8"))
    (step,) = game["steps"]
    assert step["action_id"] == "discard_0" and step["retry_count"] == 0
    confirmed = case in {"expected", "paired"}
    assert step["state_verified"] is confirmed, step
    if confirmed:
        assert game["summary"]["reason"] == "max_steps"
        (event_path,) = tmp_path.glob("*.jsonl")
        events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
        (completed,) = (event for event in events if event["event_type"] == "action_completed")
        phases = ["initial", "game_state"] if case == "paired" else ["initial", "grace", "game_state"]
        assert [v["phase"] for v in completed["metadata"]["verification"]] == phases
        assert post_click_reads == (1 if case == "paired" else 2)
    else:
        expected_error = "DISCARD_MISMATCH" if case == "different_tile" else "ACTION_TIMEOUT"
        assert step["error"] == expected_error
        assert game["summary"]["reason"] == "pause_timeout"


def test_draw_banner_is_a_terminal_observation(monkeypatch, tmp_path):
    """流局動畫先出現時，仍可直接結束牌局。"""
    draw = {"hand_cards": [], "active_animations": ["anim_round_draw"], "is_animating": True,
            "in_settlement": False, "validity": {"need_recap": True}}
    points = setup_loop(monkeypatch, tmp_path, [draw], "--pause-timeout", "0.01", "--poll", "0.005")

    assert run_real_loop.main() == 0
    assert not points
    (record_path,) = tmp_path.glob("*.game.json")
    game = json.loads(record_path.read_text(encoding="utf-8"))
    assert game["complete"] and game["summary"]["reason"] == "game_over"


@pytest.mark.parametrize("animation", ["anim_round_draw", "anim_chi"])
def test_terminal_animation_after_discard_timeout(monkeypatch, tmp_path, animation):
    """出牌已送出但未驗證時，只在新畫面明確終局才正常收尾。"""
    points = setup_loop(
        monkeypatch, tmp_path, [S17], "--full-verify", "--verify-timeout", "0.01",
        "--grace", "0", "--pause-timeout", "0.01", "--poll", "0.005",
    )

    def detect_controls(self, frame):
        assert len(points) == 2  # 只有原本的雙點出牌已經送出。
        return {"in_settlement": False, "active_animations": [animation]}

    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_controls", detect_controls, raising=False)
    terminal = animation == "anim_round_draw"
    assert run_real_loop.main() == (0 if terminal else 1)
    assert len(points) == 2
    (record_path,) = tmp_path.glob("*.game.json")
    game = json.loads(record_path.read_text(encoding="utf-8"))
    summary = game["summary"]
    assert summary["finished"] is terminal
    assert summary["reason"] == ("game_over" if terminal else "pause_timeout")
    assert summary["interventions"] == (0 if terminal else 1)
    assert summary["completed"] == 0 and summary["failed"] == 1
    (last_step,) = game["steps"]
    assert last_step["error"] == "ACTION_TIMEOUT" and not last_step["state_verified"]


@pytest.mark.parametrize("change", [
    "none", "countdown", "countdown_edge", "table", "hand", "new_tile", "turn", "center", "button",
    "unmapped_button", "footer", "size", "window", "low_confidence", "missing_stability", "animation", "settlement",
])
def test_discard_reuses_boxes_only_after_safe_fresh_capture(monkeypatch, tmp_path, change):
    """手牌區外可變動，新幀仍須重驗控制狀態與視窗。"""
    stable = {**S17, "verification": {"is_stable": True}}
    points = setup_loop(
        monkeypatch, tmp_path, [stable], "--max-steps", "1", "--no-verify", "--trace",
        "--refresh-attempts", "1", "--pause-timeout", "0.01", "--poll", "0.005",
    )
    session = run_real_loop.open_session(None)
    region = session.region
    session.locator.locate = lambda: (
        CaptureRegion(region.left + 1, region.top, region.width, region.height)
        if change == "window" else region
    )
    observed = session.frame
    fresh = observed.copy()
    changed_pixels = {
        "countdown": (40, 320), "countdown_edge": (40, 299), "table": (53, 80),
        "hand": (85, 70), "new_tile": (77, 390), "turn": (54, 200),
        "center": (35, 200), "button": (54, 320), "footer": (97, 160),
    }
    if change in changed_pixels:
        fresh[changed_pixels[change]] = 255
    if change == "size":
        fresh = fresh[:, :-1]
    captures = []

    def grab():
        captures.append(len(captures))
        return observed if len(captures) == 1 else fresh

    fresh_controls = {
        "is_my_turn": change != "turn", "is_animating": change == "animation",
        "in_settlement": change == "settlement", "action_buttons": [],
    }
    if change in {"button", "unmapped_button"}:
        name = "btn_zimo" if change == "unmapped_button" else "btn_hu"
        fresh_controls["action_buttons"] = [{"name": name, "bbox": (300, 40, 30, 20)}]
    detections, control_reads = [], []

    def detect_controls(self, image):
        control_reads.append(image.shape)
        return fresh_controls

    def detect(self, image, scan_secondary_rois=False):
        detections.append(image.shape)
        if len(detections) == 1:
            if change == "low_confidence":
                return {**stable, "hand_cards": state(HAND, low={0})["hand_cards"]}
            if change == "missing_stability":
                return S17
            return stable
        return {**stable, **fresh_controls}

    monkeypatch.setattr(session.capturer, "grab", grab)
    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_full_state", detect)
    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_controls", detect_controls, raising=False)
    run_real_loop.main()

    reused = change in {"none", "countdown", "countdown_edge", "table", "center", "footer"}
    unsafe = change in {"turn", "animation", "settlement"}
    assert len(captures) == (3 if unsafe else 2)  # 暫停時另存一次畫面。
    assert len(detections) == (1 if reused else 2)
    assert len(control_reads) == int(reused or unsafe or change in {"button", "unmapped_button"})
    if unsafe:
        assert not points
    else:
        assert len(points) == 2 and points[0] == points[1]
    (log_path,) = (path for path in tmp_path.glob("*.jsonl") if not path.name.endswith(".trace.jsonl"))
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    reuse_events = [event["payload"] for event in events if event["payload"].get("kind") == "hand_refresh_reused"]
    assert [event["reason"] for event in reuse_events] == (["unchanged_frame"] if reused else [])

    misses = [e["payload"] for e in events if e["payload"].get("kind") == "hand_refresh_reuse_missed"]
    if reused:
        assert not misses
        return
    (miss,) = misses
    reasons = {
        "hand": "hand_row_changed", "new_tile": "hand_row_changed", "size": "frame_size_changed",
        "window": "window_region_changed", "low_confidence": "hand_confidence_below_threshold",
        "missing_stability": "hand_not_confirmed", "turn": "fresh_turn_indicator_missing",
        "animation": "fresh_animation", "settlement": "fresh_settlement", "button": "action_buttons_changed",
        "unmapped_button": "action_buttons_changed",
    }
    assert miss["reason"] == reasons[change]
    if change in {"hand", "new_tile"}:
        assert miss["hand_rows"] == [57, 93]
