r"""W11 D2/D3：每一步的「建議 / 實選 / 點擊 / 前後畫面」追蹤紀錄（以局號＋步號對齊）。

做法：把 GameRunner 的 turn_fns 包一層（StepTracer.wrap_all）。每呼叫一次回合函式就是一步，
步號與 GameRunner 的 StepRecord.index 相同（兩者都是「每次呼叫回合函式 +1」）。

每步寫一行 JSONL 到 logs/<game_id>.trace.jsonl：
    suggestion          模型／策略的建議（動作、分數、原因、候選分數）
    executed_action_id  真的點下去的動作（沒點擊為 None）
    clicks              螢幕座標
    fallback            這一步是否由 baseline 代打（模型逾時、出錯、斷路）
    override            人工改選（事後用 annotate 標記，預設 None）
    manual_start        人工開下一局（事後標記）
    venue               場地：custom_page（自製頁）／real_table（真人桌）／offline
    shots               點擊前後畫面檔名（--trace-shots 才有，存在 logs\ 底下）

指令（專案根目錄，PowerShell）：
    python -m src.control.step_trace show logs\<game_id>.trace.jsonl
    python -m src.control.step_trace show logs\<game_id>.trace.jsonl --step 0
    python -m src.control.step_trace annotate logs\<game_id>.trace.jsonl --step 3 --override discard_12 --note "人工改打"
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

TRACE_VERSION = 1
VENUES = ("custom_page", "real_table", "offline")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _points(plan: Any) -> list[list[int]]:
    """ClickPlan（screen_point）或 ReactionPlan（steps）-> 螢幕座標清單。"""
    if plan is None:
        return []
    steps = getattr(plan, "steps", None)
    if steps is not None:
        return [list(s.screen_point) for s in steps]
    point = getattr(plan, "screen_point", None)
    return [list(point)] if point is not None else []


def _candidates(decision: Any) -> list[dict[str, Any]]:
    out = []
    for e in getattr(decision, "candidate_evaluations", ()) or ():
        if getattr(e, "scorable", False) and getattr(e, "score", None) is not None:
            out.append({"id": e.action_id, "score": e.score})
    return out


class StepTracer:
    def __init__(
        self,
        path: str | Path,
        game_id: str,
        *,
        venue: str = "custom_page",
        capture_fn: Callable[[], Any] | None = None,
        shots_dir: str | Path | None = None,
        policy: Any | None = None,
    ) -> None:
        if venue not in VENUES:
            raise ValueError(f"venue 必須是 {VENUES}")
        self.path = Path(path)
        self.game_id = game_id
        self.venue = venue
        self.capture_fn = capture_fn  # None = 不存前後畫面
        self.shots_dir = Path(shots_dir) if shots_dir is not None else self.path.parent
        self.policy = policy
        self.index = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():  # 重跑同一個 game_id：舊紀錄改名，不接續寫
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path.replace(self.path.with_name(f"{self.path.name}.{stamp}.bak"))

    # ------------------------------------------------------------ 寫檔

    def _write(self, record: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def write_header(self, **extra: Any) -> None:
        self._write({
            "type": "header", "trace_version": TRACE_VERSION, "game_id": self.game_id,
            "venue": self.venue, "started_at": _now(), **extra,
        })

    def _shot(self, index: int, label: str) -> str | None:
        if self.capture_fn is None:
            return None
        try:
            frame = self.capture_fn()
            if frame is None:
                return None
            import cv2
            import numpy as np

            ok, png = cv2.imencode(".png", np.ascontiguousarray(frame))
            if not ok:
                return None
            target = self.shots_dir / f"{self.game_id}_s{index:04d}_{label}.png"
            target.write_bytes(png.tobytes())
            return target.name
        except Exception:  # noqa: BLE001  存圖失敗不能影響對局
            return None

    def _fallbacks(self) -> int:
        try:
            return int(getattr(self.policy, "fallback_decisions", 0) or 0)
        except (TypeError, ValueError):
            return 0

    # ------------------------------------------------------------ 包回合函式

    def wrap(self, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def traced(snap: Any) -> Any:
            index = self.index
            self.index += 1
            before = self._shot(index, "before")
            fallback_before = self._fallbacks()
            started, t0 = _now(), time.perf_counter()
            try:
                result = fn(snap)
            except Exception as exc:  # noqa: BLE001  記錄後原樣拋出，GameRunner 會記 TURN_EXCEPTION
                self._write(self._record(
                    index, snap, None, before, None, fallback_before, started, t0,
                    error=f"{type(exc).__name__}: {exc}",
                ))
                raise
            after = self._shot(index, "after")
            pending = getattr(result, "pending", None)
            if pending is None:
                self._write(self._record(index, snap, result, before, after, fallback_before, started, t0))
            else:
                def finish(final, resolution):
                    """截圖仍在動作後拍，但最終 trace 要等主迴圈確認才能寫出。"""
                    row = self._record(index, snap, final, before, after, fallback_before, started, t0)
                    if resolution == "inferred_next_draw":
                        row["note"] = resolution
                    self._write(row)

                pending.trace = finish
            return result

        return traced

    def wrap_all(self, turn_fns: Mapping[str, Callable[[Any], Any]]) -> dict[str, Callable[[Any], Any]]:
        return {phase: self.wrap(fn) for phase, fn in turn_fns.items()}

    def _record(self, index, snap, result, before, after, fallback_before, started, t0, *, error=None):
        decision = getattr(result, "decision", None)
        receipt = getattr(result, "receipt", None)
        reason = getattr(decision, "reason", None) if decision is not None else None
        fallback = self._fallbacks() > fallback_before or (
            isinstance(reason, str) and reason.startswith("fallback")
        )
        executed = (
            decision.action.id
            if decision is not None and receipt is not None and receipt.ui_action_executed
            else None
        )
        if error is None:
            error = receipt.error_code if receipt is not None else getattr(result, "error", None)
        return {
            "type": "step",
            "game_id": self.game_id,
            "step": index,
            "phase": getattr(snap, "phase", None),
            "venue": self.venue,
            "at": started,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "snapshot": dict(getattr(snap, "detail", None) or {}),
            "suggestion": None if decision is None else {
                "action_id": decision.action.id,
                "score": decision.score,
                "reason": reason,
                "candidates": _candidates(decision),
            },
            "executed_action_id": executed,
            "clicks": _points(getattr(result, "plan", None)),
            "ui_action_executed": bool(receipt.ui_action_executed) if receipt is not None else False,
            "success": bool(getattr(result, "success", False)) and error is None,
            "skipped": bool(getattr(result, "skipped", False)),
            "state_verified": bool(receipt.state_verified) if receipt is not None else False,
            "retry_count": int(receipt.retry_count) if receipt is not None else 0,
            "latency_ms": receipt.latency_ms if receipt is not None else None,
            "error": error,
            "fallback": bool(fallback),
            "override": None,
            "manual_start": False,
            "note": None,
            "shots": {"before": before, "after": after},
        }


# ------------------------------------------------------------------ 參數與建立

def add_trace_args(parser: argparse.ArgumentParser, *, venue: str = "custom_page") -> None:
    parser.add_argument("--trace", action="store_true", help="寫每一步的追蹤紀錄 logs\\<game_id>.trace.jsonl")
    parser.add_argument("--trace-shots", action="store_true", help="追蹤時一併存每步點擊前後畫面（較慢、佔空間）")
    parser.add_argument("--venue", choices=VENUES, default=venue, help="場地標記（寫進追蹤紀錄）")


def make_tracer(args: Any, game_id: str, capture_fn: Callable[[], Any], policy: Any = None) -> StepTracer | None:
    """沒有 --trace 回傳 None。"""
    if not getattr(args, "trace", False):
        return None
    log_dir = Path(args.log_dir)
    tracer = StepTracer(
        log_dir / f"{game_id}.trace.jsonl", game_id, venue=args.venue,
        capture_fn=capture_fn if getattr(args, "trace_shots", False) else None,
        shots_dir=log_dir, policy=policy,
    )
    tracer.write_header(
        strategy_version=getattr(policy, "strategy_version", None),
        checkpoint_sha256=getattr(policy, "checkpoint_sha256", None),
        trace_shots=bool(getattr(args, "trace_shots", False)),
    )
    return tracer


# ------------------------------------------------------------------ 讀取、標記、顯示

def load_trace(path: str | Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    header = None
    steps: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("type") == "header":
            header = record
        elif record.get("type") == "step":
            steps.append(record)
    return header, steps


def summarize_trace(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = Counter(s["error"] for s in steps if s.get("error"))
    return {
        "steps": len(steps),
        "executed": sum(1 for s in steps if s.get("executed_action_id")),
        "skipped": sum(1 for s in steps if s.get("skipped")),
        "failed": sum(1 for s in steps if not s.get("success") and not s.get("skipped")),
        "fallback": sum(1 for s in steps if s.get("fallback")),
        "overrides": sum(1 for s in steps if s.get("override")),
        "manual_start": sum(1 for s in steps if s.get("manual_start")),
        "errors": dict(errors),
    }


def annotate(
    path: str | Path, step: int, *, override: str | None = None,
    manual_start: bool = False, note: str | None = None,
) -> None:
    """事後標記某一步：人工改選（override 填實際動作 id）、人工開下一局、備註。"""
    target = Path(path)
    out, found = [], False
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("type") == "step" and record.get("step") == step:
                found = True
                if override is not None:
                    record["override"] = {"action_id": override}
                if manual_start:
                    record["manual_start"] = True
                if note is not None:
                    record["note"] = note
            line = json.dumps(record, ensure_ascii=False, default=str)
        out.append(line)
    if not found:
        raise ValueError(f"找不到步號 {step}")
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    tmp.replace(target)


def format_step(record: Mapping[str, Any]) -> str:
    s = record.get("suggestion") or {}
    shots = record.get("shots") or {}
    top = sorted(s.get("candidates") or [], key=lambda c: c["score"], reverse=True)[:5]
    lines = [
        f"#{record['step']:03d} {record.get('phase')} [{record.get('venue')}] {record.get('at')}",
        f"  建議：{s.get('action_id')}（分數 {s.get('score')}）{s.get('reason')}",
        "  候選：" + ("  ".join("{}={:.3f}".format(c["id"], c["score"]) for c in top) or "-"),
        f"  實選：{record.get('executed_action_id')}  點擊：{record.get('clicks')}",
        f"  結果：success={record.get('success')} verified={record.get('state_verified')} "
        f"retry={record.get('retry_count')} latency={record.get('latency_ms')} error={record.get('error')}",
        f"  代打：{'是' if record.get('fallback') else '否'}  人工改選：{record.get('override') or '否'}  "
        f"人工開局：{'是' if record.get('manual_start') else '否'}  備註：{record.get('note') or '-'}",
        f"  畫面：前 {shots.get('before')} / 後 {shots.get('after')}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="步驟追蹤紀錄：顯示與標記")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show")
    show.add_argument("path")
    show.add_argument("--step", type=int, default=None)
    mark = sub.add_parser("annotate")
    mark.add_argument("path")
    mark.add_argument("--step", type=int, required=True)
    mark.add_argument("--override", default=None, help="人工實際改選的動作 id")
    mark.add_argument("--manual-start", action="store_true", help="這一步由人工開下一局")
    mark.add_argument("--note", default=None)
    args = parser.parse_args(argv)

    try:
        if args.command == "annotate":
            annotate(args.path, args.step, override=args.override, manual_start=args.manual_start, note=args.note)
            print(f"✅ 已標記步號 {args.step}")
            return 0
        header, steps = load_trace(args.path)
    except (OSError, ValueError) as exc:
        print(f"❌ {exc}")
        return 1

    if header:
        print(f"局 {header.get('game_id')}  場地 {header.get('venue')}  策略 {header.get('strategy_version')}  "
              f"sha256 {str(header.get('checkpoint_sha256') or '-')[:12]}")
    chosen = [s for s in steps if args.step is None or s["step"] == args.step]
    if not chosen:
        print(f"❌ 找不到步號 {args.step}")
        return 1
    for record in chosen:
        print(format_step(record))
    print("摘要：", summarize_trace(steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
