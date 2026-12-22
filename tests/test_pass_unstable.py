"""過牌後畫面尚未穩定，唯讀核對下一個碰槓提示。"""
from types import SimpleNamespace

import pytest

from src.control.action_executor import RetryPolicy
from src.control.verifier import VerifyResult
from src.control.vision_adapter import DetectorVision
from tests.test_retry import FakeVerifier, bad, ok
from tests.test_vision_reaction import btn
from tests.test_vision_turns import S16, OVER, build


def prompt(tile, player, kong=False):
    """建立有明確來源、牌面及可操作按鈕的提示。"""
    buttons = [btn("btn_peng", 250), btn("btn_pass", 340)]
    if kong:
        buttons.append(btn("btn_gang", 295))
    return dict(S16, action_buttons=buttons, active_animations=[],
                reaction_target=dict(tile=tile, player_id=player, confidence=.78))


@pytest.mark.parametrize("case", [
    "next", "grace", "same", "same_tile", "same_player", "unknown", "low", "weak_button",
    "animation", "settlement", "turn", "no_pass", "focus", "region", "pause", "no_change",
])
def test_unstable_pass(monkeypatch, case):
    """只有明確換人換牌才繼續；新提示交回主迴圈，舊提示絕不重點。"""
    before = prompt(17, 1)
    after = prompt(9, 2, True)
    if case in ("same", "same_tile"):
        after["reaction_target"]["tile"] = 17
    if case in ("same", "same_player"):
        after["reaction_target"]["player_id"] = 1
    if case == "low":
        after["reaction_target"]["confidence"] = .65
    if case == "weak_button":
        after["action_buttons"][0]["low_confidence"] = True
    if case == "no_pass":
        after["action_buttons"].pop(1)
    if case in ("animation", "settlement", "turn"):
        after[{"animation": "is_animating", "settlement": "in_settlement", "turn": "is_my_turn"}[case]] = True
    reads, events = [], []
    flags = {"focus": True, "region": True}

    def read(self, frame):
        """模擬讀取期間中斷、無法辨識或切換提示。"""
        reads.append(1)
        if case == "grace" and len(reads) <= 2:
            return before, 1
        if case in flags:
            flags[case] = False
        if case == "pause":
            runner.controller.pause()
            runner.controller.resume()
        return None if case == "unknown" else (after, 1)

    monkeypatch.setattr(DetectorVision, "read_pass_prompt", read)
    unstable = VerifyResult(case != "no_change", False, 1039, 13, .616, "ACTION_NOT_STABLE")
    verifier = FakeVerifier(([bad()] if case == "grace" else []) + [unstable, ok()])
    runner, mouse, _, _ = build(
        [before, before, after, after, OVER], verifier=verifier, retry=RetryPolicy(max_retries=2),
        logger=SimpleNamespace(log_event=lambda event, **kw: events.append(event)),
        foreground_check=lambda: flags["focus"], discard_region_guard=lambda: flags["region"],
    )
    summary = runner.run()
    first = runner.records[0]
    assert first.retry_count == 0
    if case in ("next", "grace"):
        assert summary.finished and summary.completed == 2 and summary.interventions == 0
        assert len(mouse.clicks) == 2 and first.state_verified
        assert len(reads) == (3 if case == "grace" else 1)
        assert [s.action_id for s in runner.records] == ["pass", "pass"]
        advance, = [e for e in events if e.payload.get("kind") == "vision_pass_prompt_advanced"]
        assert advance.payload["unstable"] and advance.payload["next_tile"] == 9
        receipt = next(e for e in events if e.event_type == "action_completed")
        assert receipt.metadata["verification"][-1]["phase"] == "game_state"
    else:
        assert len(mouse.clicks) == 1 and first.error == "ACTION_NOT_STABLE"
        assert not first.success and not first.state_verified
        if case == "no_change":
            assert not reads
