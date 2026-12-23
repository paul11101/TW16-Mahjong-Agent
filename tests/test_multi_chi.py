"""吃牌組合辨識及兩階段點擊。使用離線合成選單與假滑鼠。"""
import cv2
import numpy as np
import pytest

from src.control.chi_menu import menu_choices
from src.control.game_runner import PHASE_REACTION, Snapshot
from src.control.vision_melds import MeldPrompt, response_options
from src.perception.detector import MahjongDetector
from test_interface.scripted_policy import ScriptedPolicy
from tests import test_vision_turns as desktop
from tests.test_vision_melds import reaction_state
from tests.test_w13_ab import trial
from test_interface import w13_ab


HAND = (0, 1, 2, 4, 6, 7, 8, 10, 11, 12, 13, 14, 22, 23, 25, 31)
OPTIONS = response_options(MeldPrompt(24, 3, HAND), 0)[:-1]


@pytest.fixture(scope="module")
def templates():
    """與桌面偵測器共用既有模板。"""
    return MahjongDetector().templates


def menu(templates, starts=(22, 23), mark=24):
    """模擬橫排選單，紅底標出上家打的牌。"""
    image = np.zeros((1575, 2880, 3), np.uint8)
    for j, start in enumerate(starts):
        for i in range(3):
            x = 1292 + (j + 2 - len(starts)) * 538 + i * 142
            image[897:918, x:x + 142] = (64, 0, 211)
            face = cv2.resize(templates[str(start + i)], (138, 174))
            if start + i == mark:
                face = cv2.addWeighted(face, .65, np.full_like(face, (0, 15, 190)), .35, 0)
            image[941:1115, x + 2:x + 140] = face
    return image


@pytest.mark.parametrize("width", [2880, 1920, 1440])
def test_order(templates, width):
    """選項交換位置後依牌面映射，忽略設定列。"""
    frame = menu(templates, (23, 22))
    frame[1190:] = 255
    frame = cv2.resize(frame, (width, round(width * 1575 / 2880)))
    choices = menu_choices(frame, templates, 24, OPTIONS)
    assert [b.choice_id for b in choices] == ["chi_23_24_25", "chi_22_23_24"]


def test_three(templates):
    """三種吃法須完整辨識。"""
    options = response_options(MeldPrompt(24, 3, (*HAND[:-1], 26)), 0)[:-1]
    choices = menu_choices(menu(templates, (24, 22, 23)), templates, 24, options)
    assert [b.choice_id for b in choices] == ["chi_24_25_26", "chi_22_23_24", "chi_23_24_25"]


@pytest.mark.parametrize("starts,mark", [((22,), 24), ((22, 22), 24), ((22, 23), 23),
                                          ((22, 24), 24), ((22, 23), None)])
def test_invalid(templates, starts, mark):
    """缺組、重複、目標錯誤或無紅底不得點擊。"""
    assert not menu_choices(menu(templates, starts, mark), templates, 24, OPTIONS)


@pytest.mark.parametrize("case", ["left", "right", "pass", "missing", "focus", "region",
                                  "pause", "changed", "wrong_hand", "exception"])
def test_flow(templates, case, monkeypatch):
    """從模型決策到實際按鈕與選組，再核對暗牌，失敗不可重點。"""
    monkeypatch.setattr(desktop.SeqDetector, "templates", templates, raising=False)
    monkeypatch.setattr(desktop.SeqDetector, "base_height", 1575)
    monkeypatch.setattr(desktop, "REGION", desktop.CaptureRegion(0, 45, 2880, 1575))
    monkeypatch.setattr(desktop, "FRAME_SIZE", (2880, 1575))
    before = reaction_state(HAND, 24, 3, "btn_chi")
    before["reaction_target"]["confidence"] = .92
    for i, button in enumerate(before["action_buttons"]):
        button["bbox"] = (2010 + i * 300, 910, 200, 200)
    selected = "pass" if case == "pass" else OPTIONS[int(case == "right")].id
    used = (23, 25) if case in ("right", "wrong_hand") else (22, 23)
    after = desktop.state([t for t in HAND if t not in used])
    flags = dict(focus=True, region=True)
    melds = []
    runner, mouse, _, turns = desktop.build(
        [before, after, after], own_melds=melds, multi_chi=True, policy=ScriptedPolicy(selected),
        foreground_check=lambda: flags["focus"], discard_region_guard=lambda: flags["region"])
    blank = np.zeros((1575, 2880, 3), np.uint8)
    image = menu(templates)
    count = 0

    def capture():
        """第一點後才顯示選單，第二點後回到牌桌。"""
        nonlocal count
        if len(mouse.clicks) != 1:
            return blank
        count += 1
        if case == "exception":
            raise ValueError("bad frame")
        if count == 2:
            if case in flags:
                flags[case] = False
            if case == "pause":
                runner.controller.pause()
                runner.controller.resume()
        if case == "missing" or (case == "changed" and count > 1):
            return blank
        return image

    runner.controller.capture = capture
    result = turns[PHASE_REACTION](Snapshot(PHASE_REACTION, data=before))
    assert result.receipt.retry_count == 0
    if case == "pass":
        assert result.success and mouse.clicks == [(2410, 1055)] and not melds
    elif case in ("left", "right", "wrong_hand"):
        assert len(mouse.clicks) == 2 and mouse.clicks[0] == (2110, 1055)
        x, y = mouse.clicks[1]
        assert abs(x - (2044 if case == "right" else 1506)) < 10 and 1030 < y < 1110
        assert result.success is (case != "wrong_hand")
        assert bool(melds) == result.success
        if melds:
            assert tuple(melds[0].tiles) == OPTIONS[int(case == "right")].tiles
    else:
        assert not result.success and not melds and mouse.clicks == [(2110, 1055)]
        assert result.receipt.should_stop


def test_cli(trial, monkeypatch):
    """批次旗標確實傳給真人桌，攔截子程序避免啟動遊戲。"""
    from types import SimpleNamespace
    from test_interface.run_real_loop import build_parser
    calls = []

    def fake(cmd, **kw):
        """只解析參數。"""
        calls.append(build_parser().parse_args(cmd[4:]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(w13_ab.subprocess, "run", fake)
    assert w13_ab.main([str(trial[0]), "play", "--random-table", "--multi-chi", "--live"]) == 1
    assert calls[0].multi_chi and calls[0].auto_melds
