"""W11 D2：步驟追蹤（StepTracer）測試。不需要視窗、瀏覽器、模型。

    python -m pytest tests/test_step_trace.py -v
"""

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.step_trace import (
    StepTracer,
    add_trace_args,
    annotate,
    format_step,
    load_trace,
    main,
    make_tracer,
    summarize_trace,
)

FRAME = np.zeros((10, 12, 3), dtype=np.uint8)


def make_result(*, reason="model m: logit = 1.0", plan=None, executed=True, error=None):
    decision = SimpleNamespace(
        action=SimpleNamespace(id="discard_3"), score=0.8, reason=reason,
        candidate_evaluations=(
            SimpleNamespace(action_id="discard_3", score=1.5, scorable=True),
            SimpleNamespace(action_id="x", score=None, scorable=False),
        ),
    )
    receipt = SimpleNamespace(
        ui_action_executed=executed, state_verified=executed, retry_count=0,
        latency_ms=12.5, error_code=error,
    )
    return SimpleNamespace(
        decision=decision, receipt=receipt, success=executed and error is None,
        skipped=False, error=error, plan=plan or SimpleNamespace(screen_point=(10, 20)),
    )


def snap(phase="my_turn"):
    return SimpleNamespace(phase=phase, detail={"hand_count": 17})


def test_step_records_suggestion_click_and_shots(tmp_path):
    path = tmp_path / "g.trace.jsonl"
    tracer = StepTracer(path, "g", capture_fn=lambda: FRAME, policy=SimpleNamespace(fallback_decisions=0))
    result = make_result()

    assert tracer.wrap(lambda s: result)(snap()) is result

    _, steps = load_trace(path)
    step = steps[0]
    assert step["step"] == 0 and step["phase"] == "my_turn" and step["venue"] == "custom_page"
    assert step["suggestion"]["action_id"] == "discard_3"
    assert step["suggestion"]["candidates"] == [{"id": "discard_3", "score": 1.5}]
    assert step["executed_action_id"] == "discard_3" and step["clicks"] == [[10, 20]]
    assert step["success"] is True and step["fallback"] is False and step["override"] is None
    for label in ("before", "after"):
        assert (tmp_path / step["shots"][label]).is_file()
    assert step["shots"]["before"] == "g_s0000_before.png"


def test_step_numbers_follow_calls_across_phases(tmp_path):
    tracer = StepTracer(tmp_path / "g.trace.jsonl", "g")
    fns = tracer.wrap_all({"my_turn": lambda s: make_result(), "reaction": lambda s: make_result()})

    fns["my_turn"](snap())
    fns["reaction"](snap("reaction"))
    fns["my_turn"](snap())

    _, steps = load_trace(tmp_path / "g.trace.jsonl")
    assert [(s["step"], s["phase"]) for s in steps] == [(0, "my_turn"), (1, "reaction"), (2, "my_turn")]
    assert steps[0]["shots"] == {"before": None, "after": None}  # 沒給 capture_fn 就不存圖


def test_reaction_plan_points_and_fallback_detection(tmp_path):
    policy = SimpleNamespace(fallback_decisions=0)
    tracer = StepTracer(tmp_path / "g.trace.jsonl", "g", policy=policy)
    plan = SimpleNamespace(steps=(SimpleNamespace(screen_point=(1, 2)), SimpleNamespace(screen_point=(3, 4))))

    def turn(_snap):
        policy.fallback_decisions += 1  # 模型逾時，由 baseline 代打
        return make_result(plan=plan)

    tracer.wrap(turn)(snap("reaction"))
    tracer.wrap(lambda s: make_result(reason="fallback (Timeout): x"))(snap())

    _, steps = load_trace(tmp_path / "g.trace.jsonl")
    assert steps[0]["clicks"] == [[1, 2], [3, 4]] and steps[0]["fallback"] is True
    assert steps[1]["fallback"] is True  # 沒有計數器也能從原因判斷


def test_exception_is_recorded_and_reraised(tmp_path):
    tracer = StepTracer(tmp_path / "g.trace.jsonl", "g")

    def boom(_snap):
        raise RuntimeError("策略壞了")

    with pytest.raises(RuntimeError, match="策略壞了"):
        tracer.wrap(boom)(snap())

    _, steps = load_trace(tmp_path / "g.trace.jsonl")
    assert "RuntimeError" in steps[0]["error"] and steps[0]["success"] is False
    assert steps[0]["suggestion"] is None and steps[0]["executed_action_id"] is None


def test_existing_trace_is_archived(tmp_path):
    path = tmp_path / "g.trace.jsonl"
    path.write_text("old\n", encoding="utf-8")
    StepTracer(path, "g")

    assert not path.exists()
    assert len(list(tmp_path.glob("g.trace.jsonl.*.bak"))) == 1


def test_annotate_summary_and_show(tmp_path, capsys):
    path = tmp_path / "g.trace.jsonl"
    tracer = StepTracer(path, "g", venue="real_table")
    tracer.write_header(strategy_version="model_x", checkpoint_sha256="ab" * 32)
    tracer.wrap(lambda s: make_result())(snap())
    tracer.wrap(lambda s: make_result(executed=False, error="ACTION_TIMEOUT"))(snap())

    annotate(path, 1, override="discard_9", note="人工改打")
    annotate(path, 0, manual_start=True)
    with pytest.raises(ValueError, match="找不到步號"):
        annotate(path, 9, note="x")

    header, steps = load_trace(path)
    assert header["venue"] == "real_table" and header["strategy_version"] == "model_x"
    assert steps[1]["override"] == {"action_id": "discard_9"} and steps[1]["note"] == "人工改打"
    summary = summarize_trace(steps)
    assert summary["steps"] == 2 and summary["overrides"] == 1 and summary["manual_start"] == 1
    assert summary["failed"] == 1 and summary["errors"] == {"ACTION_TIMEOUT": 1}
    assert "人工改選：{'action_id': 'discard_9'}" in format_step(steps[1])

    assert main(["show", str(path), "--step", "1"]) == 0
    assert "discard_9" in capsys.readouterr().out
    assert main(["show", str(path), "--step", "7"]) == 1
    assert main(["annotate", str(path), "--step", "0", "--note", "ok"]) == 0


def test_make_tracer_only_with_flag(tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default=str(tmp_path))
    add_trace_args(parser, venue="real_table")

    assert make_tracer(parser.parse_args([]), "g", lambda: FRAME) is None

    args = parser.parse_args(["--trace", "--trace-shots"])
    policy = SimpleNamespace(strategy_version="model_x", checkpoint_sha256="f" * 64, fallback_decisions=0)
    tracer = make_tracer(args, "g", lambda: FRAME, policy)
    assert tracer.venue == "real_table" and tracer.capture_fn is not None
    header, _ = load_trace(tmp_path / "g.trace.jsonl")
    assert header["strategy_version"] == "model_x" and header["trace_shots"] is True