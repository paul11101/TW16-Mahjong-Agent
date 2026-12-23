"""桌面暗槓與取消同時出現時的回合防護。"""
from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.perception.detector import MahjongDetector
from tests.test_vision_kong import example, play


def prompt():
    """單一暗槓和同時可見的取消鈕。"""
    before, after, melds = example("an")
    before["action_buttons"].append({"name": "btn_pass", "bbox": (315, 39, 30, 20), "confidence": .98})
    return before, after, melds


def cleared(before):
    """取消後手牌相同，牌框移動。"""
    result = deepcopy(before)
    result["action_buttons"] = []
    for card in result["hand_cards"]:
        x, y, w, h = card["bbox"]
        card["bbox"] = x + 8, y, w, h
    return result


def test_cancel_then_discard():
    """取消單擊、出牌雙擊，使用取消後的新框並合併點擊計畫。"""
    before, _, melds = prompt()
    clean = cleared(before)
    result, clicks, _, _ = play(before, before, [clean, clean], melds, "discard_4")
    x = next(c["bbox"][0] for c in clean["hand_cards"] if c["name"] == "4") + 12
    assert clicks == [(335, 56), (x, 82), (x, 82)]
    assert result.success and result.decision.action.id == "discard_4" and not melds
    assert result.plan.screen_points == (clicks[0], clicks[1])


def test_choose_kong_only_once():
    """選槓時不碰取消。"""
    before, after, melds = prompt()
    result, clicks, _, _ = play(before, before, [after, after], melds)
    assert result.success and clicks == [(283, 56)] and len(melds) == 1


@pytest.mark.parametrize("issue", ["only_pass", "missing", "duplicate", "weak", "disabled", "unknown"])
def test_bad_prompt(issue):
    """候選不完整或取消不可靠，禁止直接棄牌。"""
    before, _, melds = prompt()
    fresh = deepcopy(before)
    buttons = fresh["action_buttons"]
    if issue == "only_pass":
        before["action_buttons"].pop(0)
        buttons.pop(0)
    elif issue == "missing":
        buttons.pop()
    elif issue == "duplicate":
        buttons.append(buttons[-1])
    elif issue == "weak":
        buttons[-1]["confidence"] = .5
    elif issue == "disabled":
        buttons[-1]["enabled"] = False
    else:
        buttons.append({"name": "btn_ting", "bbox": (300, 40, 10, 20), "confidence": .9})
    result, clicks, _, _ = play(before, fresh, [], melds, "discard_4")
    assert not result.success and not clicks


@pytest.mark.parametrize("issue", ["still_open", "low", "different", "turn", "animation", "settlement"])
def test_failed_cancel_stops(issue):
    """取消後第二幀不可信時鎖住後續點擊，避免把取消記為已棄牌。"""
    before, _, melds = prompt()
    clean = cleared(before)
    last = deepcopy(clean)
    if issue == "still_open":
        last = before
    elif issue == "low":
        last["hand_cards"][0]["low_confidence"] = True
    elif issue == "different":
        last["hand_cards"][0]["name"] = "32"
    elif issue == "turn":
        last["is_my_turn"] = False
    elif issue == "animation":
        last["is_animating"] = True
    else:
        last["in_settlement"] = True
    result, clicks, controller, again = play(before, before, [clean, last], melds, "discard_4")
    assert not result.success and result.decision is None and not melds
    controller.resume()
    assert not again().success and clicks == [(335, 56)]


def test_enlarged_kong(tmp_path):
    """合成 110% 槓鈕及遮暗的藍色回合箭頭。"""
    template = np.random.default_rng(7).integers(0, 256, (362, 351, 3), dtype=np.uint8)
    (tmp_path / "btn_gang.png").write_bytes(cv2.imencode(".png", template)[1].tobytes())
    detector = MahjongDetector(str(tmp_path))
    frame = np.zeros((1980, 3550, 3), np.uint8)
    cv2.fillConvexPoly(frame, np.array([[1720, 1290], [1830, 1290], [1775, 1355]]), (78, 45, 0))
    assert not detector.detect_controls(frame)["is_my_turn"]
    frame[1111:1509, 2420:2806] = cv2.resize(template, (0, 0), fx=1.1, fy=1.1)
    data = detector.detect_controls(frame)
    button, = data["action_buttons"]
    assert button["name"] == "btn_gang" and button["bbox"] == (2420, 1111, 386, 398)
    assert data["is_my_turn"]

