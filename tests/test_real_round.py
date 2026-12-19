"""真人桌收集模式離線驗收。所有輸入、滑鼠及結算均為測試資料。"""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.capture import ScreenCapture
from src.control.game_runner import PHASE_MY_TURN, PHASE_REACTION, Snapshot
from src.control.model_adapter import ModelPolicy
from src.control.real_round import RoundRecorder, ask_score, configure_recording
from src.control.step_trace import StepTracer, load_trace
from src.control.vision_adapter import DetectorVision
from src.strategy.action_mask import CHI_OFFSET, PASS_INDEX, WIN_INDEX
from src.strategy.experience import collect_real, read_round
from test_interface import run_real_loop as loop
from tests.test_real_loop import setup_loop
from tests.test_vision_kong import example
from tests.test_vision_melds import SINGLE_CHI, PONG_HAND, reaction_state
from tests.test_vision_turns import HAND, S17, OVER, build, state


@pytest.mark.parametrize("args", [
    ["--table-id", "t"], ["--record-round"], ["--record-round", "--table-id", " "],
    ["--record-round", "--table-id", "t", "--auto-melds"],
    ["--record-round", "--table-id", "t", "--policy", "model"],
    *[["--record-round", "--table-id", "t", "--auto-melds", "--policy", "model", arg]
      for arg in ("--no-confirm", "--no-verify", "--venue=custom_page")],
])
def test_reject_invalid_args(args):
    """不完整或關閉驗證的收集設定應在開啟工作階段前拒絕。"""
    parser = loop.build_parser()
    with pytest.raises(SystemExit):
        configure_recording(parser, parser.parse_args(args))


@pytest.mark.parametrize("answers, result", [
    (["-50", "y"], -50), (["invalid", "1.2", "0", "Y"], 0), (["+25", "y"], 25),
    ([""], None), (["12", "n"], None),
])
def test_score(monkeypatch, answers, result):
    """不自動將未確認、空白、格式錯誤換成零。"""
    reply = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _: next(reply))
    assert ask_score() == result


def test_no_overwrite(tmp_path):
    """重複局號不得改動原 trace。"""
    trace = tmp_path / "demo.trace.jsonl"
    trace.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        RoundRecorder(None, tmp_path, "demo", "T1")
    assert trace.read_bytes() == b"original"


def run_demo(monkeypatch, tmp_path, *, target=True, max_steps=10, score="-120", wrong=False):
    """用真實 BC 模型及模擬視窗，依序出牌、過、胡，點擊後像素變化由假滑鼠驅動。"""
    if not Path("models/bc_v2.pt").is_file():
        pytest.skip("需要 models/bc_v2.pt")
    cancel = {"name": "btn_pass", "bbox": (310, 40, 30, 20), "confidence": 0.97}
    win = {"name": "btn_hu", "bbox": (260, 40, 30, 20), "confidence": 0.98}
    # 固定的 bc_v2 在此手牌選 27；舊後圖少了 33，保留為拒絕發布的反例。
    remaining = HAND.copy()
    remaining.remove(33 if wrong else 27)
    after = dict(state(remaining, turn=False), validity={"is_valid": True},
                 verification={"is_stable": True})
    states = [S17, S17, {**after, "action_buttons": [cancel]},
              {**after, "action_buttons": [win]}, OVER]
    points = setup_loop(
        monkeypatch, tmp_path, states, "--record-round", "--auto-melds", "--table-id", " T1 ",
        "--policy", "model", "--checkpoint", "models/bc_v2.pt", "--full-verify",
        "--max-steps", str(max_steps), "--poll", "0.001", "--pause-timeout", "0.01",
        "--idle-timeout", "1", "--advance-timeout", "1", "--verify-timeout", "0.6", "--grace", "0",
    )
    session = loop.open_session(None)
    session.locator.locate = lambda: session.region
    monkeypatch.setattr(ScreenCapture, "grab", lambda self: np.full((100, 400, 3), len(points)*50, np.uint8))
    monkeypatch.setattr(DetectorVision, "_match_reaction_target",
                        lambda self, frame: {"tile": 8, "player_id": 3} if target else None)
    replies = iter([score, "y"] if target and max_steps > 3 else [])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    return loop.main(), points


def test_wrong_discard_blocks_publication(monkeypatch, tmp_path):
    """即使畫面已穩定，少錯牌也須暫停、留下失敗 trace 並拒絕發布。"""
    code, points = run_demo(monkeypatch, tmp_path, wrong=True)
    assert code != 0 and len(points) == 2
    assert not list(tmp_path.glob("*.round.json"))
    assert len(list(tmp_path.glob("*.round.draft.json"))) == 1
    trace, = tmp_path.glob("*.trace.jsonl")
    _, (row,) = load_trace(trace)
    assert row["executed_action_id"] == "discard_27"
    assert row["ui_action_executed"] and not row["success"] and not row["state_verified"]
    record, = tmp_path.glob("*.game.json")
    assert json.loads(record.read_text(encoding="utf8"))["steps"][0]["error"] == "DISCARD_MISMATCH"


def test_round_trip_through_official_reader(monkeypatch, tmp_path):
    """正式入口、原 trace、嚴格驗收、同桌分組及終局淨分一併驗證。"""
    code, points = run_demo(monkeypatch, tmp_path)
    assert code == 0 and len(points) == 4
    path, = tmp_path.glob("*.round.json")
    trace, = tmp_path.glob("*.trace.jsonl")
    header, rows = load_trace(trace)
    table, transitions = read_round(path)
    assert table == "T1" and header["venue"] == "real_table"
    assert len(transitions) == len(rows) == 3
    assert [s.reward for s in transitions] == [0, 0, -120]
    assert [s.done for s in transitions] == [False, False, True]
    assert [s.record.decision.action.id for s in transitions[1:]] == ["pass", "win_8"]
    assert [len(s.record.legal_actions) for s in transitions[1:]] == [1, 1]
    assert len(transitions[0].record.legal_actions) > 1
    assert transitions[1].record.observation.discards[3] == (8,)
    assert all(s.record.observation.seat_wind is None for s in transitions)
    assert all(r["suggestion"]["reason"].startswith("model ") for r in rows)
    train, audit = collect_real(tmp_path, {"T1"})
    assert len(train) == 3 and not audit["rejected"]
    held, audit = collect_real(tmp_path, set())
    assert not held and audit["held_out"] == {header["game_id"]: "T1"}
    for key, value in [("fallback", True), ("override", "pass"), ("state_verified", False),
                       ("step", 4), ("skipped", True), ("executed_action_id", "unknown")]:
        changed = [header, dict(rows[0], **{key: value}), *rows[1:]]
        trace.write_text("\n".join(json.dumps(r) for r in changed), encoding="utf8")
        with pytest.raises(ValueError):
            read_round(path)


@pytest.mark.parametrize("options", [{"max_steps": 1}, {"target": False}, {"score": ""}])
def test_ineligible_round_only_keeps_draft(monkeypatch, tmp_path, options):
    """觸及上限、缺反應來源或缺結算均不得產出成品或偽造模型來源。"""
    code, points = run_demo(monkeypatch, tmp_path, **options)
    assert code != 0 and points
    assert not list(tmp_path.glob("*.round.json"))
    draft, = tmp_path.glob("*.round.draft.json")
    data = json.loads(draft.read_text(encoding="utf8"))
    assert data["completed"] is False and data["score_delta"] is None
    trace, = tmp_path.glob("*.trace.jsonl")
    _, rows = load_trace(trace)
    assert len(rows) == len(data["steps"])
    if options.get("target") is False:
        assert data["steps"][1] is None
        assert rows[1]["suggestion"]["reason"] == "vision reaction: click pass"


@pytest.mark.parametrize("kind,expected", [
    ("chi", "chi_3_4_5"), ("pong", "pong_33"),
    ("ming", "kong_4"), ("an", "kong_4"), ("jia", "kong_4"),
])
def test_capture_meld_and_kong_inputs(kind, expected, tmp_path, monkeypatch):
    """假分數選擇副露，重拍的第二次推論不得多寫一步或記入操作後的手牌。"""
    if kind in ("chi", "pong"):
        hand, tile, source, name, used = (
            (SINGLE_CHI, 5, 3, "btn_chi", (3, 4)) if kind == "chi"
            else (PONG_HAND, 33, 2, "btn_peng", (33, 33))
        )
        before = reaction_state(hand, tile, source, name)
        remaining = list(hand)
        for t in used:
            remaining.remove(t)
        after, melds = state(remaining), []
    else:
        before, after, melds = example(kind)
        before["action_buttons"][0].pop("enabled")
    phase = PHASE_MY_TURN if before["is_my_turn"] else PHASE_REACTION
    # 動作編碼中吃碰槓位於棄牌之後，胡與過之前。
    backend = SimpleNamespace(predict=lambda features, mask: [
        float(CHI_OFFSET <= i < WIN_INDEX) for i in range(len(mask))
    ])
    policy = ModelPolicy(backend, model_version="offline_test")
    recorder = RoundRecorder(policy, tmp_path, "g", "T1")
    tracer = StepTracer(recorder.trace, "g", venue="real_table", policy=recorder)
    tracer.write_header(strategy_version=policy.strategy_version)
    _, mouse, _, turns = build([before, after, after], own_melds=melds, policy=recorder,
                                record_round=True, single_click=nullcontext)
    turn = recorder.wrap(tracer.wrap(turns[phase]))
    result = turn(Snapshot(phase=phase, fingerprint="start", data=before))
    assert result.success and result.receipt.state_verified and len(mouse.clicks) == 1
    assert result.decision.action.id == expected
    assert policy.model_decisions == (2 if phase == PHASE_REACTION else 1)
    assert len(recorder.steps) == 1
    original = recorder.trace.read_bytes()
    monkeypatch.setattr("src.control.real_round.ask_score", lambda: 0)
    recorder.finish(SimpleNamespace(finished=True, reason="game_over", steps=1))
    assert recorder.trace.read_bytes() == original
    _, transitions = read_round(recorder.output)
    record = transitions[0].record
    assert record.decision.action.id == expected and transitions[0].reward == 0
    assert len(record.observation.hand) == len(before["hand_cards"])
    assert len(record.observation.melds[0]) == int(kind == "jia")


@pytest.mark.parametrize("prefer_pass,win", [(False, False), (True, False), (True, True), (False, True)])
def test_multiple_chi_and_win_priority(tmp_path, prefer_pass, win):
    """候選必須完整，不能將安全過牌或優先胡牌偽裝成模型選擇。"""
    before = reaction_state((13, 13, 13, 14, 16, 16, 18, 19, 21, 23, 23, 30, 30, 1, 2, 3),
                            15, 3, "btn_hu" if win else "btn_chi")
    chosen = PASS_INDEX if prefer_pass else (WIN_INDEX if win else CHI_OFFSET + 7 + 4)
    backend = SimpleNamespace(predict=lambda x, mask: [float(i == chosen) for i in range(len(mask))])
    recorder = RoundRecorder(ModelPolicy(backend), tmp_path, "g", "T1")
    _, mouse, _, turns = build([before], policy=recorder, own_melds=[], record_round=True)
    result = recorder.wrap(turns[PHASE_REACTION])(Snapshot(phase=PHASE_REACTION, fingerprint="r", data=before))
    assert len(mouse.clicks) == 1
    assert result.decision.action.action.value == ("win" if win else "pass")
    expected = {"win_15", "pass"} if win else {"chi_13_14_15", "chi_14_15_16", "pass"}
    assert {a.id for a in recorder.calls[0][2]} == expected
    if win == prefer_pass:
        assert recorder.steps == [None] and result.decision.reason.startswith("vision reaction:")
    else:
        assert {a["id"] for a in recorder.steps[0]["legal_actions"]} == expected


def test_inferred_next_draw_only_keeps_draft(tmp_path, monkeypatch):
    """正常繼續下一輪，但即使最後完整結算也不能發布推定局。"""
    from tests.test_discard_check import seen
    from tests.test_retry import FakeVerifier, ok

    backend = SimpleNamespace(predict=lambda features, mask: [
        float(i in (33, 26)) for i in range(len(mask))
    ])
    policy = ModelPolicy(backend, model_version="offline_test")
    recorder = RoundRecorder(policy, tmp_path, "g", "T1")
    tracer = StepTracer(recorder.trace, "g", venue="real_table", policy=recorder)
    tracer.write_header(strategy_version=policy.strategy_version)
    frames = [seen(HAND, turn=True), seen([*HAND[:-1], 26], turn=True), seen(HAND[:-1]), OVER]
    runner, mouse, detector, turns = build(
        frames, confirm=False, policy=recorder, record_round=True, verify_discard=True,
        defer_discard=True, verifier=FakeVerifier([ok(), ok()]),
    )
    runner.turn_fns = {phase: recorder.wrap(tracer.wrap(turn)) for phase, turn in turns.items()}
    summary = runner.run()
    assert summary.finished and summary.completed == 2 and detector.calls == 4
    assert len(mouse.clicks) == 2
    _, rows = load_trace(recorder.trace)
    assert [r["note"] for r in rows] == ["inferred_next_draw", None]
    monkeypatch.setattr("src.control.real_round.ask_score", lambda: pytest.fail("不得詢問淨分"))
    with pytest.raises(ValueError, match="只保留草稿"):
        recorder.finish(summary)
    assert recorder.draft.exists() and not recorder.output.exists()
