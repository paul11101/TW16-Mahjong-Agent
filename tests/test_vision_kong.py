"""W12 D2 桌面槓牌整合測試。使用合成辨識結果及假滑鼠，不啟動遊戲。"""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.common.schemas import ActionType
from src.control.action_executor import RetryPolicy
from src.control.game_runner import PHASE_MY_TURN, PHASE_REACTION, Snapshot
from src.control.model_adapter import ModelPolicy, TorchScriptBackend
from src.control.mouse import RepeatClickMouse
from src.control.vision_adapter import DetectorVision, boxes_from_buttons
from src.control.vision_kong import confirmed_button
from src.perception.detector import MahjongDetector
from src.rules.game_state import Meld
from test_interface.run_real_loop import single_button_click
from test_interface import run_real_loop
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_real_loop import setup_loop
from tests.test_turn_actions import JIA_HAND, KONG_HAND, PONG4, TWO_KONG_HAND
from tests.test_vision_melds import reaction_state
from tests.test_vision_turns import build, cards, state


def example(kind):
    """建立三種槓操作前及補入牌 9 後的固定畫面。"""
    melds = [deepcopy(PONG4)] if kind == "jia" else []
    hand = list(JIA_HAND if melds else KONG_HAND)
    if kind == "ming":
        hand.remove(4)
        before = reaction_state(hand, 4, 2, "btn_gang")
    else:
        before = {**state(hand), "action_buttons": [
            {"name": "btn_gang", "bbox": (263, 39, 30, 20), "confidence": 0.95},
        ]}
    before["action_buttons"][0]["enabled"] = True
    after = {**state([t for t in hand if t != 4] + [9]), "melds": cards([4] * 4)}
    return before, after, melds


def play(before, fresh, after, melds, action="kong_4", *, confirm=True, policy=None):
    """從快照執行一次回合，實際包上連點器，記錄每個實體點擊。"""
    phase = PHASE_MY_TURN if before["is_my_turn"] else PHASE_REACTION
    runner, mouse, _, turns = build(
        [fresh, *after], own_melds=melds, policy=policy or ScriptedPolicy(action),
        single_click=lambda: single_button_click(repeat), confirm=confirm,
        retry=RetryPolicy(max_retries=2),
    )
    repeat = RepeatClickMouse(mouse, times=2 if phase == PHASE_MY_TURN else 1, gap=0)
    runner.controller.mouse = repeat
    snap = Snapshot(phase=phase, fingerprint="same", data=before)
    result = turns[phase](snap)
    assert repeat.times == (2 if phase == PHASE_MY_TURN else 1)
    return result, mouse.clicks, runner.controller, lambda: turns[phase](snap)


@pytest.mark.parametrize("name", ["btn_chi", "btn_peng", "btn_gang"])
def test_visible_meld_button_default(name):
    """真人桌顯示即代表可用；有提供狀態時只接受布林 True。"""
    button = {"name": name, "bbox": (263, 39, 30, 20)}
    assert boxes_from_buttons([button])[0].enabled
    for value in (True, False, None, 1, "false"):
        box, = boxes_from_buttons([{**button, "enabled": value}])
        assert box.enabled is (value is True)


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("kind,source", [("ming", 2), ("an", 0), ("jia", 1)])
def test_one_click_and_confirmed_replacement(kind, source, explicit):
    """槓鈕用重拍後座標單點，加槓不得重複增加副露組數。"""
    before, after, melds = example(kind)
    if not explicit:
        before["action_buttons"][0].pop("enabled")
    fresh = deepcopy(before)
    fresh["action_buttons"][0]["bbox"] = (270, 39, 30, 20)
    result, clicks, _, _ = play(before, fresh, [after, after], melds)
    assert result.success and result.receipt.state_verified
    assert result.receipt.retry_count == 0 and clicks == [(290, 56)]
    assert len(melds) == 1 and melds[0].tiles == [4] * 4
    assert melds[0].kong_type == kind and melds[0].from_player == source


@pytest.mark.parametrize("kind", ["ming", "an", "jia"])
@pytest.mark.parametrize("issue", ["unknown", "disabled", "weak", "duplicate", "gone"])
def test_ambiguous_button_never_clicks(kind, issue):
    """即使關閉普通出牌重拍，槓仍須確認可點性和唯一性。"""
    before, after, melds = example(kind)
    fresh = deepcopy(before)
    button = fresh["action_buttons"][0]
    if issue == "unknown":
        button["enabled"] = None
    elif issue == "disabled":
        button["enabled"] = False
    elif issue == "weak":
        button["confidence"] = 0.5
    elif issue == "duplicate":
        fresh["action_buttons"].append(dict(button))
    else:
        fresh["action_buttons"].pop(0)
    result, clicks, controller, _ = play(before, fresh, [after], melds, confirm=False)
    assert not result.success and not clicks and controller.is_paused


@pytest.mark.parametrize("kind", ["ming", "an", "jia"])
@pytest.mark.parametrize("issue", ["no_meld", "no_draw", "wrong_hand", "fifth_copy", "unstable", "changing"])
def test_unverified_kong_locks_after_resume(kind, issue):
    """逾時、手牌不符或兩幀補牌不一致時，不提交、不重點。"""
    before, after, melds = example(kind)
    original = deepcopy(melds)
    if issue == "no_meld":
        after["melds"].pop()
    elif issue == "no_draw":
        after["hand_cards"].pop()
    elif issue == "wrong_hand":
        after["hand_cards"][0]["name"] = "8"
    elif issue == "fifth_copy":
        after["hand_cards"][-1]["name"] = "4"
    elif issue == "unstable":
        after["verification"] = {"is_stable": False}
    other = deepcopy(after)
    if issue == "changing":
        other["hand_cards"][-1]["name"] = "8"
    result, clicks, controller, resume = play(before, before, [after, other] * 3, melds)
    assert result.receipt.ui_action_executed and not result.receipt.state_verified
    assert controller.is_paused and result.receipt.retry_count == 0
    controller.resume()
    assert not resume().success and controller.is_paused
    assert len(clicks) == 1 and melds == original


def test_two_kongs_block_before_deciding():
    """兩組暗槓無法唯一映射時零點擊。"""
    before, after, melds = example("an")
    before["hand_cards"] = cards(TWO_KONG_HAND)
    result, clicks, controller, _ = play(before, before, [after], melds)
    assert not result.success and not clicks and controller.is_paused


def test_missing_target_blocks_ming():
    """缺少他家棄牌來源時不能猜測明槓。"""
    before, after, melds = example("ming")
    before.pop("reaction_target")
    result, clicks, controller, _ = play(before, before, [after], melds)
    assert not result.success and not clicks and controller.is_paused


def test_decline_added_kong_keeps_double_discard():
    """策略選擇棄牌時保留原碰與雙擊。"""
    before, after, melds = example("jia")
    result, clicks, _, _ = play(before, before, [after], melds, "discard_4")
    assert result.success and len(clicks) == 2 and clicks[0] == clicks[1]
    assert melds == [PONG4]


def test_decline_ming_can_pass():
    """模型可略過明槓，過牌不能寫入副露。"""
    before, after, melds = example("ming")
    result, clicks, _, _ = play(before, before, [after], melds, "pass")
    assert result.success and clicks == [(332, 56)] and not melds


@pytest.mark.parametrize("flags, expected", [
    ({}, "btn_peng"),
    ({"confidence": 0.99}, "btn_gang"),
    ({"low_confidence": True}, "btn_gang"),
    ({"enabled": False}, "btn_gang"),
    ({"enabled": True}, "btn_gang"),
])
def test_recheck_peng_preserves_uncertain_or_explicit_state(tmp_path, flags, expected):
    """碰模板完全吻合仍須有足夠分差，且不覆蓋低信心或已標記狀態。"""
    detector = MahjongDetector(template_dir=str(tmp_path))
    template = np.random.default_rng(5).integers(0, 256, (60, 60, 3), dtype=np.uint8)
    detector.templates["btn_peng"] = template
    gray = detector._small_gray(cv2.resize(template, (30, 30), interpolation=cv2.INTER_AREA), 1.0)
    original = {"name": "btn_gang", "bbox": (100, 50, 30, 30), "confidence": 0.76, **flags}
    buttons = [original.copy()]
    detector._recheck_peng(buttons, gray, {"left": 100, "top": 50}, 990, 1.0)
    assert buttons[0]["name"] == expected
    assert buttons[0]["bbox"] == original["bbox"]
    if expected == "btn_gang":
        assert buttons == [original]


@pytest.mark.needs_data
@pytest.mark.parametrize("hide, expected", [
    (None, ["btn_peng", "btn_gang", "btn_pass"]),
    ("gang", ["btn_peng", "btn_pass"]),
    ("peng", ["btn_gang", "btn_pass"]),
])
def test_native_peng_and_gang(hide, expected):
    """原圖的碰、槓應分開辨識，遮掉其中一顆也不能將另一顆誤分類。"""
    path = Path("data/raw/game_stream_02/frame_00013.png")
    if not path.is_file():
        pytest.skip("未提供真人桌原始畫面")
    frame = cv2.imread(str(path))
    if hide:
        left = 2175 if hide == "gang" else 1825
        frame[1040:1410, left:left + 350] = 0
    buttons = MahjongDetector().detect_controls(frame)["action_buttons"]
    assert [b["name"] for b in buttons] == expected
    assert all(b.get("enabled") is not True for b in buttons if b["name"] == "btn_gang")


@pytest.mark.needs_data
def test_saved_prompt_native_and_normalized():
    """同一張存檔重播兩次，驗證按鈕可用與畫面穩定是兩個條件。"""
    path = Path("data/raw/game_stream_02/frame_00013.png")
    if not path.is_file():
        pytest.skip("未提供真人桌原始畫面")
    vision = DetectorVision(MahjongDetector(), scan_reaction_target=True)
    frame = cv2.imread(str(path))
    data = vision.detect(frame)
    boxes = vision.button_boxes()
    assert {b.action for b in boxes} == {"pong", "kong", "pass"}
    assert data["reaction_target"]["tile"] == 19
    assert data["reaction_target"]["player_id"] == 1
    gang, = [b for b in boxes if b.action == "kong"]
    pong, = [b for b in boxes if b.action == "pong"]
    assert 1830 <= pong.center[0] <= 2160 and pong.enabled and gang.enabled
    assert 2190 <= gang.center[0] <= 2505 and 1060 <= gang.center[1] <= 1390
    assert not data["verification"]["is_stable"] and not confirmed_button(data, boxes)
    stable = vision.detect(frame)
    assert stable["verification"]["is_stable"]
    assert confirmed_button(stable, vision.button_boxes())
    disabled = deepcopy(stable)
    for button in disabled["action_buttons"]:
        if button["name"] == "btn_gang":
            assert "enabled" not in button
            button["enabled"] = False
    assert not confirmed_button(disabled, vision.button_boxes())


@pytest.mark.parametrize("kind", ["an", "ming"])
@pytest.mark.parametrize("enabled", [True, "missing", None, False])
def test_real_loop_auto_melds(monkeypatch, tmp_path, kind, enabled):
    """從正式入口驗證缺欄位可單點，停用或無效狀態暫停，不碰實機。"""
    before, after, _ = example(kind)
    if enabled == "missing":
        before["action_buttons"][0].pop("enabled")
    else:
        before["action_buttons"][0]["enabled"] = enabled
    points = setup_loop(
        monkeypatch, tmp_path, [before, after], "--auto-melds", "--full-verify",
        "--max-steps", "1", "--trace", "--pause-timeout", "0.01", "--poll", "0.005",
    )
    monkeypatch.setattr(run_real_loop, "ActionPolicy", lambda **_: ScriptedPolicy("kong_4"))
    monkeypatch.setattr(DetectorVision, "_match_reaction_target", lambda self, image: before.get("reaction_target"))
    run_real_loop.main()
    trace, = tmp_path.glob("*.trace.jsonl")
    header, step = map(json.loads, trace.read_text(encoding="utf-8").splitlines())
    assert header["venue"] == "real_table"
    if enabled is True or enabled == "missing":
        assert points == [(283, 56)]
        assert step["state_verified"] and step["executed_action_id"] == "kong_4"
        assert step["retry_count"] == 0
    else:
        assert not points and not step["ui_action_executed"]
        assert step["error"] == "STATE_MISMATCH"


def test_ming_source_changed():
    """重拍來源改變代表不同提示，不得沿用先前決策。"""
    before, after, melds = example("ming")
    fresh = deepcopy(before)
    fresh["reaction_target"]["player_id"] = 1
    result, clicks, controller, _ = play(before, fresh, [after], melds)
    assert not clicks and not result.success and controller.is_paused


def test_gang_does_not_override_win():
    """反應提示同時有胡時仍保留原本的胡優先。"""
    before, after, melds = example("ming")
    before["action_buttons"][0].pop("enabled")
    before["action_buttons"].append({"name": "btn_hu", "bbox": (245, 20, 20, 20), "confidence": 0.99})
    result, clicks, _, _ = play(before, before, [after], melds)
    assert result.success and result.decision.action.id == "win"
    assert clicks == [(260, 37)] and not melds


def test_no_meld_mode_keeps_original_discard():
    """未啟用自動副露時，不會把槓交給模型。"""
    before, after, _ = example("an")
    result, clicks, _, _ = play(before, before, [after], None, "discard_4")
    assert result.success and len(clicks) == 2 and clicks[0] == clicks[1]


@pytest.mark.needs_data
def test_bc_v2_kong_examples():
    """將指定版本範例的自身手牌投影成桌面辨識輸入，補牌與按鈕為測試資料。"""
    checkpoint = Path("models/bc_v2.pt")
    samples = Path("models/bc_v2_expected_actions.json")
    if not checkpoint.is_file() or not samples.is_file():
        pytest.skip("未提供 bc_v2 權重或固定動作範例")
    payload = json.loads(samples.read_text(encoding="utf-8"))
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == payload["model_sha256"]
    if not digest.startswith("9eda083d"):
        pytest.skip("此投影測試僅針對 W12 已核對的 bc_v2 版本")
    policy = ModelPolicy(TorchScriptBackend(checkpoint))
    checked = set()
    for case in payload["cases"]:
        kongs = [a for a in case["legal_actions"] if a["action"] == "kong"]
        if len(kongs) != 1:
            continue
        tile, kind = kongs[0]["tile"], kongs[0]["kong_type"]
        obs = case["observation"]
        hand = obs["hand"]
        # 桌面視角自身為 0，測試用吃、碰來源設為 3，不讀取對手暗牌。
        melds = [Meld(meld_type=ActionType.PONG if len(set(m)) == 1 else ActionType.CHI,
                      tiles=m, from_player=3) for m in obs["melds"][obs["seat"]]]
        if kind == "ming":
            before = reaction_state(hand, tile, 3, "btn_gang")
            before["action_buttons"].append(
                {"name": "btn_peng", "bbox": (245, 31, 17, 17), "confidence": 0.93}
            )
        else:
            before = {**state(hand), "action_buttons": [
                {"name": "btn_gang", "bbox": (263, 39, 30, 20), "confidence": 0.95},
            ]}
        before["action_buttons"][0]["enabled"] = True
        after = {**state([t for t in hand if t != tile] + [1]), "melds": cards([tile] * 4)}
        result, clicks, _, _ = play(before, before, [after], melds, policy=policy)
        assert result.success and result.decision.action.id == case["expected_action_id"]
        if result.decision.action.action == ActionType.KONG:
            assert result.receipt.state_verified and clicks == [(283, 56)]
        else:
            assert len(clicks) == 2 and clicks[0] == clicks[1]
        checked.add(kind)
    assert checked == {"ming", "an", "jia"} and policy.fallback_decisions == 0
