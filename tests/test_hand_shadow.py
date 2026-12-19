"""手牌列影子診斷。假桌面、假滑鼠，結果不參與操作。"""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.hand_shadow import HandShadow
from src.control.vision_adapter import DetectorVision
from src.control.vision_melds import ExpectedMeld, MeldVerifier
from src.perception.verifier import MultiFrameVerifier
from test_interface import run_real_loop
from tests.test_discard_check import seen
from tests.test_discard_pending import setup
from tests.test_meld_timeout import HAND as MELD_HAND
from tests.test_vision_turns import HAND, state


def image():
    """模擬手牌出現在 y=60 至 89 的 400×100 客戶區。"""
    return np.zeros((100, 400, 3), dtype=np.uint8)


def sample(tiles=HAND[:-1], **kw):
    """組合一份已經辨識過的畫面及牌框縮放倍率。"""
    return image(), seen(tiles, **kw), 1.0


def test_cli_default():
    """一般執行不啟用。"""
    parser = run_real_loop.build_parser()
    assert not parser.parse_args([]).hand_shadow
    assert parser.parse_args(["--hand-shadow"]).hand_shadow


@pytest.mark.parametrize("change,reason", [
    ("center", "match"), ("row", "row_changed"), ("size", "size_changed"),
    ("scale", "scale_changed"), ("turn", "match"), ("button", "match"),
    ("tile", "mismatch"), ("bbox", "mismatch"), ("low", "mismatch"),
    ("confidence", "mismatch"), ("count", "mismatch"), ("margin", "mismatch"),
])
def test_compare(change, reason):
    """只比較暗牌，控制區仍採用當前畫面；同像素卻不同牌也要留下警訊。"""
    shadow = HandShadow()
    window = shadow.window("discard", HAND[:-1], .6)
    frame, data, back = sample(stable=False)
    first = window.observe((frame, data, back))
    assert first["reason"] == "first" and not first["candidate"]
    current = deepcopy(data)
    other = frame.copy()
    card = current["hand_cards"][0]
    if change == "center":
        other[35, 0] = 1
    if change == "row":
        other[75, -1] = 1
    if change == "size":
        other = other[:, :-1]
    if change == "scale":
        back = .9
    if change == "tile":
        card["name"] = "5"
    if change == "bbox":
        card["bbox"] = (11, 60, 15, 30)
    if change == "turn":
        current["is_my_turn"] = True
    if change == "button":
        current["action_buttons"] = [{"name": "btn_peng"}]
    if change == "low":
        card["low_confidence"] = True
    if change == "confidence":
        card["confidence"] = .55
    if change == "margin":
        card["margin"] = .01
    if change == "count":
        current["hand_cards"].pop()
    original = deepcopy(current)
    info = window.observe((other, current, back))
    assert info["reason"] == reason and info["cost_ms"] >= 0
    assert info["candidate"] is (reason in ("match", "mismatch"))
    assert current == original
    assert shadow.totals["discard"]["pairs"] == 1
    assert shadow.totals["discard"]["mismatches"] == int(reason == "mismatch")


@pytest.mark.parametrize("bad", ["wrong", "low", "settlement", "animation", "invalid", "missing", "cached"])
def test_bad_source(bad):
    """舊資料不可靠，絕不可當下一幀的候選。"""
    window = HandShadow().window("discard", HAND[:-1], .6)
    frame, data, back = sample()
    if bad == "wrong":
        data["hand_cards"][0]["name"] = "31"
    if bad == "low":
        data["hand_cards"][0]["low_confidence"] = True
    if bad == "settlement":
        data["in_settlement"] = True
    if bad == "animation":
        data["is_animating"] = True
    if bad == "invalid":
        data["validity"] = {"is_valid": False, "need_recap": True}
    window.observe(None if bad == "missing" else (frame, data, back), cached=bad == "cached")
    assert not window.observe(sample())["candidate"]


def test_window_isolation():
    """只在同一動作的相鄰時間點比較，禁止把快取當成獨立樣本。"""
    shadow = HandShadow()
    previous = shadow.window("discard", HAND[:-1], .6)
    previous.observe(sample())
    assert previous.observe(sample(), cached=True)["reason"] == "existing_cache"
    assert not previous.observe(sample())["candidate"]
    previous.observe(None)
    assert not previous.observe(sample())["candidate"]
    assert shadow.window("discard", HAND[:-1], .6).observe(sample())["reason"] == "first"
    assert shadow.totals["discard"]["candidates"] == 0


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("wrong", [False, True])
def test_discard_observation(enabled, wrong):
    """即使首幀因未穩定被 snapshot 丟棄，也可在不多辨識的前提下比較。"""
    after = HAND[1:] if wrong else HAND[:-1]
    frames = [seen(HAND, turn=True), seen(HAND[:-1], stable=False), seen(after)]
    if wrong:
        frames.append(seen(after))
    runner, mouse, detector, events = setup(frames)
    vision = runner.observe_fn.__self__.vision
    shadow = HandShadow()
    if enabled:
        vision.hand_shadow = shadow
    summary = runner.run()
    assert summary.completed == int(not wrong)
    assert len(mouse.clicks) == 1 and detector.calls == len(frames)
    record, = runner.records
    assert ("hand_shadow" in record.detail) is enabled
    if enabled:
        rows = record.detail["hand_shadow"]
        assert [r["reason"] for r in rows[:2]] == ["first", "mismatch" if wrong else "match"]
        assert len(rows) == len(frames) - 1
        assert shadow.totals["discard"]["candidates"] == 1
    if wrong:
        assert record.error == "DISCARD_MISMATCH"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_meld_history(enabled, changed):
    """第一幀 16→14 的預期驟降不可丟；若原流程已重用，不列為命中。"""
    history = MultiFrameVerifier()
    history.update(state(HAND[:-1])["hand_cards"])
    calls = []

    def detect(frame, **kwargs):
        """觸發原視覺組的多幀與張數檢查。"""
        calls.append(1)
        data = state(MELD_HAND)
        cards = data["hand_cards"]
        return dict(data, verification=history.update(cards), validity=history.validate_state(cards))

    vision = DetectorVision(SimpleNamespace(base_height=100, verifier=history, detect_full_state=detect))
    if enabled:
        vision.hand_shadow = HandShadow()
    a, b = image(), image()
    b[45, 20] = int(changed)
    ctrl = SimpleNamespace(is_running=True, capture=iter([a, b]).__next__, pause_count=0)
    verifier = MeldVerifier(ExpectedMeld(None, tuple(MELD_HAND)), ctrl, vision, (400, 100), 1,
                            min_confidence=.6, attempts=2, poll_interval=0, sleep=lambda _: None,
                            clock=lambda: 0, foreground_check=None, base_verifier=None)
    result = verifier.wait()
    assert result.verified and result.polls == 2
    assert len(calls) == (2 if changed else 1)
    assert [r["reason"] for r in verifier.poll_details] == ["recapture", "confirmed"]
    detail = verifier.poll_details[1]
    assert ("hand_shadow" in detail) is enabled
    if enabled:
        assert detail["hand_shadow"]["reason"] == ("match" if changed else "existing_cache")
        assert vision.hand_shadow.totals["meld"]["candidates"] == int(changed)


@pytest.mark.parametrize("enabled", [False, True])
def test_real_entry_and_log(monkeypatch, tmp_path, capsys, enabled):
    """正式入口加假視窗，比較開關前後同樣三次辨識、雙擊一次與最終成功紀錄。"""
    import json
    from src.control.capture import ScreenCapture
    from test_interface.scripted_policy import ScriptedPolicy
    from tests.test_real_loop import setup_loop

    args = ["--hand-shadow"] if enabled else []
    points = setup_loop(monkeypatch, tmp_path, [seen(HAND, turn=True)], "--trace",
                        "--no-confirm", "--full-verify", "--max-steps", "1", "--poll", "0.001",
                        "--pause-timeout", "0.02", "--verify-timeout", "1", *args)
    monkeypatch.setattr(run_real_loop, "ActionPolicy", lambda **_: ScriptedPolicy("discard_33"))
    monkeypatch.setattr(ScreenCapture, "grab", lambda self: np.full((100, 400, 3), len(points)*50, np.uint8))
    calls = []

    def detect(self, frame, **kwargs):
        """點擊後第一次尚未穩定，第二次確認成功。"""
        calls.append(len(points))
        return seen(HAND[:-1], stable=len(calls) >= 3) if points else seen(HAND, turn=True)

    monkeypatch.setattr(run_real_loop.MahjongDetector, "detect_full_state", detect)
    assert run_real_loop.main() == 1  # max_steps，不是終局
    assert calls == [0, 2, 2] and len(points) == 2
    game, = tmp_path.glob("*.game.json")
    data = json.loads(game.read_text(encoding="utf8"))
    assert data["summary"]["reason"] == "max_steps" and data["steps"][0]["success"]
    base = game.name.split(".")[0]
    events = [json.loads(s)["payload"] for s in (tmp_path / (base+".jsonl")).read_text(encoding="utf8").splitlines()]
    outcome, = [e for e in events if e.get("kind") == "vision_discard_confirmed"]
    assert ("hand_shadow" in outcome) is enabled
    assert ("手牌影子 出牌" in capsys.readouterr().out) is enabled
    summary = [e for e in events if e.get("kind") == "hand_shadow_summary"]
    assert len(summary) == int(enabled)
    if enabled:
        assert outcome["hand_shadow"][1]["reason"] == "match"
        assert summary[0]["discard"]["pairs"] == summary[0]["discard"]["candidates"] == 1
        assert summary[0]["meld"]["pairs"] == 0


def test_malformed_diagnostic_fails_closed():
    """診斷不能使正式操作拋例外，壞資料後不跨幀重用。"""
    shadow = HandShadow()
    window = shadow.window("discard", HAND[:-1], .6)
    window.observe(sample())
    info = window.observe((image(), {"hand_cards": [{}]}, 1.0))
    assert info["reason"] == "diagnostic_error" and not info["candidate"]
    assert info["error"] == "KeyError" and shadow.totals["discard"]["errors"] == 1
    assert not window.observe(sample())["candidate"]


def test_no_alias_or_cross_pause():
    """擷取器重用同一陣列也能偵測變化；中斷時不可沿用前一幀。"""
    window = HandShadow().window("discard", HAND[:-1], .6)
    item = sample()
    window.observe(item)
    item[0][60, 300, 0] = 1
    assert window.observe(item)["reason"] == "row_changed"
    assert window.observe(item, interrupted=True)["reason"] == "interrupted"
    assert not window.observe(item)["candidate"]



@pytest.mark.parametrize("score,score_only", [(.949999, True), (.60, True), (.599999, False)])
def test_score_drift_and_threshold(score, score_only):
    """保留所有原始差異，門檻兩側即使只差極小也須另外警示。"""
    shadow = HandShadow()
    window = shadow.window("discard", HAND[:-1], .6)
    window.observe(sample())
    other = sample()
    other[1]["hand_cards"][2]["confidence"] = score
    info = window.observe(other)
    assert info["reason"] == "mismatch" and info["differences"] == ["confidence"]
    assert info["score_only"] is score_only
    assert info["threshold_changed"] is not score_only
    assert info["max_confidence_delta"] == pytest.approx(abs(.95-score))
    totals = shadow.summary()["discard"]
    assert totals["mismatches"] == 1 and totals["score_only"] == int(score_only)
    assert totals["other_mismatches"] == int(not score_only)
    assert totals["candidate_rate"] == 1.


def test_failed_meld_jsonl_details():
    """正式副露記錄仍保留失敗原因，錯手牌不當成可重用來源。"""
    from src.control.game_runner import PHASE_REACTION, Snapshot
    from tests.test_meld_timeout import BEFORE
    from tests.test_vision_turns import build

    events = []
    logger = SimpleNamespace(log_event=lambda event, **kw: events.append(event.payload))
    runner, mouse, _, turns = build([BEFORE, seen(MELD_HAND[:-1], turn=True)], own_melds=[], logger=logger)
    runner.observe_fn.__self__.vision.hand_shadow = HandShadow()
    result = turns[PHASE_REACTION](Snapshot(PHASE_REACTION, data=BEFORE))
    assert result.error == "ACTION_TIMEOUT" and len(mouse.clicks) == 1
    rows = [p for p in events if p.get("kind") == "vision_meld_poll"]
    assert len(rows) == 6 and all(r["reason"] == "hand_mismatch" for r in rows)
    assert all(not r["hand_shadow"]["candidate"] for r in rows)
    assert rows[1]["hand_shadow"]["reason"] == "unexpected_hand"
