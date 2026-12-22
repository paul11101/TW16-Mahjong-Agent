"""W13 連續兩個碰牌提示：舊座標不重點，第二個提示須交回主迴圈。"""
from types import SimpleNamespace

import pytest

from src.control.verifier import VerifyResult
from src.control.vision_adapter import DetectorVision
from tests.test_pass_unstable import prompt
from tests.test_retry import FakeVerifier, ok
from tests.test_vision_turns import build, OVER


@pytest.mark.parametrize("case", ["old", "transition", "unknown", "weak", "never", "same_player",
                                  "same_tile", "pause", "region", "focus", "end", "turn", "direct"])
def test_double_pong(case, monkeypatch, tmp_path):
    """第一張可能仍是舊提示；最多再取一張，新舊提示必須換人且換牌。"""
    before, after = prompt(16, 2), prompt(28, 3)
    weak = prompt(28, 3)
    weak["action_buttons"][0]["low_confidence"] = True
    reads, events, images = [], [], []
    flags = {"region": True, "focus": True}

    def read(self, frame):
        """模擬同按鈕、轉場、遮擋和第二幀中斷。"""
        reads.append(1)
        if case in ("end", "turn"):
            self.pass_read_reason = "round_over" if case == "end" else "my_turn"
            return None
        if len(reads) == 1 and case != "direct":
            if case in ("transition", "unknown"):
                self.pass_read_reason = "animation" if case == "transition" else "target_unknown"
                return None
            return (weak if case == "weak" else before), 1
        if case in flags:
            flags[case] = False
        if case == "pause":
            runner.controller.pause()
            runner.controller.resume()
        return {"same_player": prompt(28, 2), "same_tile": prompt(16, 3),
                "never": before}.get(case, after), 1

    monkeypatch.setattr(DetectorVision, "read_pass_prompt", read)
    unstable = VerifyResult(True, False, 1026, 13, .751, "ACTION_NOT_STABLE")
    runner, mouse, _, _ = build(
        [before, before, after, after, OVER], verifier=FakeVerifier([unstable, ok()]),
        logger=SimpleNamespace(log_event=lambda event, **kw: events.append(event)),
        foreground_check=lambda: flags["focus"], discard_region_guard=lambda: flags["region"],
        debug_dir=str(tmp_path), queue_image=lambda path, image: images.append(path.name),
    )
    summary = runner.run()
    first = runner.records[0]
    assert first.retry_count == 0
    assert len(reads) == (1 if case in ("end", "turn", "direct") else 2)
    polls = [e.payload for e in events if e.payload.get("kind") == "vision_pass_poll"]
    assert polls and all(p["image"] in images for p in polls)
    if case in ("old", "transition", "unknown", "weak", "direct"):
        assert summary.completed == 2 and summary.finished and not summary.interventions
        assert first.success and first.state_verified and len(mouse.clicks) == 2
        assert polls[-1]["reason"] == "advanced"
        assert (polls[-1]["tile"], polls[-1]["player"]) == (28, 3)
    else:
        assert not first.success and not first.state_verified and len(mouse.clicks) == 1
        assert first.error == "ACTION_NOT_STABLE"
