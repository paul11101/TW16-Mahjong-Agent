"""整局流程（W6 D1~D5）：觀察 -> 判斷階段 -> 出牌／反應 -> 確認畫面前進 -> 直到牌局結束。

和 supervisor 的差別：supervisor 跑「事先排好的回合清單」；真實對局的回合是動態的
（對手打牌、吃碰槓都會改變下一步），所以這裡每一輪都重新觀察，再決定要做什麼。

職責（整合端）：
- D1 串整局：observe_fn 回傳 Snapshot（階段 + 指紋），依階段呼叫對應的回合函式。
- D2 每動作後驗證：動作成功後，指紋沒變就不再動作（不重複點擊）；
     超過 advance_timeout 還沒前進 -> NOT_ADVANCED，暫停等人處理。
     （像素層級的驗證仍在 verifier；這裡是「遊戲層級」的驗證。）
- D3 完整事件日誌：暫停原因、整局摘要（game_finished）都寫進 JSONL。
- D4 防重複點擊／逾時：已點擊卻失敗 -> 暫停或在確認終局後收尾；沒點擊的失敗才自動重試（有次數上限）。
- D5 可回放：每一步寫進 <game_id>.game.json（每步存檔，中途當機也留得住）。
- W7 點擊計數：controller.mouse 有 count（CountingMouse）時，每一步記錄實際點擊數與計畫點擊數，
     摘要的 extra_clicks 就是「超過 計畫點擊 + 重試」的點擊（重複點擊）。

不做：辨識、規則、策略、實際點擊（這些在回合函式裡，由 pipeline 提供）。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Hashable, Mapping, NamedTuple, Sequence

from src.common.events import EventType
from src.common.logger import AppLogger
from src.control.controller import AgentController
from src.control.errors import (
    ERR_ACTION_NOT_STABLE,
    ERR_ACTION_TIMEOUT,
    ERR_DISCARD_UNCONFIRMED,
    ERR_IDLE_TIMEOUT,
    ERR_NOT_ADVANCED,
    ERR_OBSERVE_FAILED,
    ERR_TURN_EXCEPTION,
    RETRY_TURN_ERRORS,
)
from src.control.event_log import log_info
from src.control.util import atomic_write_json, p95, wait_until_running

PHASE_MY_TURN = "my_turn"  # 輪到自己出牌
PHASE_REACTION = "reaction"  # 他家打牌，自己可以吃碰槓胡過
PHASE_WAITING = "waiting"  # 等別人
PHASE_OVER = "over"  # 牌局結束
ACTION_PHASES = (PHASE_MY_TURN, PHASE_REACTION)


@dataclass(frozen=True)
class Snapshot:
    """一次觀察的結果。

    fingerprint：能代表「這個畫面」的可雜湊值；動作之後畫面有前進，指紋一定要改變
        （例如：階段、手牌、剩餘牌數、最後一張打出的牌）。
    detail：要寫進 JSONL 的簡單資訊（可 JSON 序列化）。
    data：給回合函式用的原始資料（不寫進 JSONL、不參與比較）。
    """

    phase: str
    fingerprint: Hashable = None
    detail: dict[str, Any] = field(default_factory=dict)
    data: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class StepRecord:
    index: int
    attempt: int  # 同一個畫面的第幾次嘗試
    phase: str
    action_id: str | None
    success: bool
    skipped: bool
    ui_action_executed: bool
    state_verified: bool
    retry_count: int
    latency_ms: float | None
    error: str | None
    detail: dict[str, Any]
    at: str
    clicks: int = 0  # 這一步實際點了幾次（controller.mouse 有 count 才有值）
    planned_clicks: int = 0  # 計畫要點幾次（出牌 1、吃／槓選組合 2、其他 1）
    turn_ms: float | None = None  # 整個回合函式耗時（重拍 + 決策 + 點擊 + 驗證）
    decision_ms: float | None = None  # 其中策略 decide 的耗時


@dataclass(frozen=True)
class GameRunSummary:
    game_id: str
    finished: bool
    reason: str
    steps: int
    completed: int
    skipped: int
    failed: int  # 失敗的「嘗試」次數（重試也各算一次，不從分母刪除）
    interventions: int  # 暫停等人處理的次數
    ui_actions: int  # ui_action_executed=True 的回執數（操作成功率分母）
    ui_success: int
    verified_actions: int
    retries: int
    error_codes: dict[str, int]
    latency_p95_ms: float | None
    duration_s: float
    physical_clicks: int  # 實際點擊總數
    extra_clicks: int  # 超過（計畫點擊 + 重試）的點擊，也就是重複點擊
    latencies_ms: list[float]  # UI 動作的 latency 原始樣本（批次合併 p95 用）

    @property
    def unattended(self) -> bool:
        """整局無人工介入完成。"""
        return self.finished and self.interventions == 0

    @property
    def ui_success_rate(self) -> float | None:
        return self.ui_success / self.ui_actions if self.ui_actions else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Acted:
    fingerprint: Hashable
    at: float
    expect_change: bool


class _StepOutcome(NamedTuple):
    record: StepRecord
    result: Any
    raised: bool  # 回合函式是否拋出例外


class GameRunner:
    def __init__(
        self,
        controller: AgentController,
        *,
        game_id: str,
        observe_fn: Callable[[], Snapshot | None],
        turn_fns: Mapping[str, Callable[[Snapshot], Any]],
        logger: AppLogger | None = None,
        next_event_id: Callable[[], str] | None = None,
        record_path: str | Path | None = None,
        poll_interval: float = 0.2,
        advance_timeout: float = 5.0,
        idle_timeout: float | None = 60.0,
        pause_timeout: float | None = None,
        max_steps: int = 500,
        max_step_attempts: int = 3,
        max_observe_failures: int = 3,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        on_pause: Callable[[str | None], None] | None = None,
        strategy_version: str | None = None,
        decision_ms_fn: Callable[[], float | None] | None = None,
        game_over_probe: Callable[[], bool] | None = None,
        observe_failure_probe: Callable[[], bool] | None = None,
        discard_end_probe: Callable[[float], bool] | None = None,
        click_spans: list[tuple[float, float]] | None = None,
        paced_poll: Callable[[], bool] | None = None,
    ) -> None:
        if max_step_attempts < 1 or max_steps < 1 or max_observe_failures < 1:
            raise ValueError("max_step_attempts / max_steps / max_observe_failures 至少為 1")

        self.controller = controller
        self.game_id = game_id
        self.observe_fn = observe_fn
        self.turn_fns = dict(turn_fns)
        self.logger = logger
        self._next_event_id = next_event_id
        self.record_path = Path(record_path) if record_path is not None else None
        self.poll_interval = poll_interval
        self.advance_timeout = advance_timeout
        self.idle_timeout = idle_timeout
        self.pause_timeout = pause_timeout
        self.max_steps = max_steps
        self.max_step_attempts = max_step_attempts
        self.max_observe_failures = max_observe_failures
        self._clock = clock
        self._sleep = sleep
        self.on_pause = on_pause
        self.strategy_version = strategy_version
        self.decision_ms_fn = decision_ms_fn
        self.game_over_probe = game_over_probe
        self.observe_failure_probe = observe_failure_probe
        self.discard_end_probe = discard_end_probe
        self.click_spans = click_spans
        self.paced_poll = paced_poll

        self.records: list[StepRecord] = []
        self.error_counts: Counter[str] = Counter()
        self.interventions = 0
        self._attempts: dict[Hashable, int] = {}
        self._acted: _Acted | None = None
        self._idle_since: float | None = None
        self._observe_failures = 0

    # ------------------------------------------------------------ 內部工具

    def _log(self, kind: str, event_type: EventType = EventType.SYSTEM_INFO, **payload: Any) -> None:
        hint = " ".join(
            f"{k}={payload[k]}" for k in ("phase", "action_id", "error", "attempt", "success")
            if payload.get(k) is not None
        )
        log_info(
            self.logger, self._next_event_id, self.game_id, kind,
            event_type=event_type, console_message=f"GameRunner: {kind} {hint}".rstrip(), **payload,
        )

    def _pause_for_human(self, error: str | None, *, count: bool = True, **extra: Any) -> None:
        """暫停等人處理。count=False：這個錯誤已經記在某一步的紀錄裡，不要重複計入錯誤碼。"""
        self.interventions += 1
        if error and count:
            self.error_counts[error] += 1
        if self.on_pause is not None:
            try:
                self.on_pause(error)
            except Exception as exc:  # noqa: BLE001  除錯用的回呼不能影響流程
                self._log("on_pause_error", error=f"{type(exc).__name__}: {exc}")
        self._log("runner_paused", error=error, **extra)
        self.controller.pause()  # 不在 RUNNING 時是 no-op

    def _wait_until_running(self) -> str | None:
        """回傳 None 代表可以繼續；否則回傳結束原因。"""
        return wait_until_running(
            self.controller, poll_interval=self.poll_interval,
            pause_timeout=self.pause_timeout, sleep=self._sleep,
        )

    def _mouse_count(self) -> int:
        try:
            return int(getattr(self.controller.mouse, "count", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _pop_decision_ms(self) -> float | None:
        if self.decision_ms_fn is None:
            return None
        try:
            value = self.decision_ms_fn()
        except Exception:  # noqa: BLE001  計時不能影響流程
            return None
        return None if value is None else float(value)

    def _safe_observe(self) -> Snapshot | None:
        try:
            return self.observe_fn()
        except Exception as exc:  # noqa: BLE001  讀不到畫面不應讓整個程式當掉
            self._log("observe_error", error=f"{type(exc).__name__}: {exc}")
            return None

    def _game_over_after_unverified_action(self, record: StepRecord, deadline=None) -> bool:
        """只有點擊已送出、驗證逾時或未穩定時，才額外確認畫面是否已終局。"""
        if (not record.ui_action_executed or not self.controller.observation_current
                or record.error not in (ERR_ACTION_TIMEOUT, ERR_ACTION_NOT_STABLE, ERR_DISCARD_UNCONFIRMED)):
            return False
        try:
            if deadline is not None and self.discard_end_probe is not None:
                # 張數驟降後僅用原核對期限的餘額看結算。不可降回單幀判定。
                remaining = min(5., deadline - self._clock())
                if remaining <= 0:
                    return False
                generation = self.controller.pause_count
                confirmed = self.discard_end_probe(remaining)
                return (confirmed and self.controller.observation_current
                        and self.controller.pause_count == generation and self._clock() < deadline)
            return self.game_over_probe is not None and self.game_over_probe()
        except Exception as exc:  # noqa: BLE001  讀不到新畫面時延續既有暫停流程。
            self._log("game_over_probe_error", error=f"{type(exc).__name__}: {exc}")
            return False

    def _act(self, snap: Snapshot, index: int, attempt: int) -> _StepOutcome:
        """呼叫回合函式，回傳 (紀錄, 結果, 是否為例外)。"""
        fn = self.turn_fns.get(snap.phase)
        if fn is None:
            raise KeyError(f"沒有階段 {snap.phase!r} 的回合函式")

        clicks_before = self._mouse_count()
        self._pop_decision_ms()  # 清掉上一回合殘留的計時
        start = time.perf_counter()
        result: Any = None
        raised = False
        message: str | None = None
        try:
            result = fn(snap)
        except Exception as exc:  # noqa: BLE001  策略／規則的錯誤不能讓整局崩潰，記錄後暫停
            raised = True
            message = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        decision_ms = self._pop_decision_ms()
        clicks = max(0, self._mouse_count() - clicks_before)

        receipt = getattr(result, "receipt", None)
        decision = getattr(result, "decision", None)
        plan = getattr(result, "plan", None)
        steps = getattr(plan, "steps", None)
        planned = len(steps) if steps is not None else (1 if plan is not None else 0)
        detail = dict(snap.detail)
        if self.strategy_version:
            detail["strategy_version"] = self.strategy_version
        if decision is not None:
            detail["reason"] = decision.reason
            detail["candidates"] = [
                {"id": e.action_id, "score": e.score}
                for e in getattr(decision, "candidate_evaluations", ())
                if e.score is not None
            ]
        if message:
            detail["exception"] = message

        if raised:
            error: str | None = ERR_TURN_EXCEPTION
        elif receipt is not None:
            error = receipt.error_code
        else:
            error = getattr(result, "error", None)

        record = StepRecord(
            index=index,
            attempt=attempt,
            phase=snap.phase,
            action_id=decision.action.id if decision is not None else None,
            success=bool(getattr(result, "success", False)) and not raised,
            skipped=bool(getattr(result, "skipped", False)) and not raised,
            ui_action_executed=bool(receipt.ui_action_executed) if receipt is not None else clicks > 0,
            state_verified=bool(receipt.state_verified) if receipt is not None else False,
            retry_count=int(receipt.retry_count) if receipt is not None else 0,
            latency_ms=(
                receipt.latency_ms if receipt is not None and receipt.latency_ms is not None
                else (None if raised else elapsed_ms)
            ),
            error=error,
            detail=detail,
            at=datetime.now(timezone.utc).isoformat(),
            clicks=clicks,
            planned_clicks=planned,
            turn_ms=elapsed_ms,
            decision_ms=decision_ms,
        )
        return _StepOutcome(record, result, raised)

    def _summary(self, finished: bool, reason: str, started: float) -> GameRunSummary:
        records = self.records
        errors = Counter(self.error_counts)
        for r in records:
            if not r.success and not r.skipped and r.error:
                errors[r.error] += 1  # 每一步失敗各計一次；暫停原因（NOT_ADVANCED 等）另計在 error_counts

        ui = [r for r in records if r.ui_action_executed]
        latencies = [r.latency_ms for r in ui if r.latency_ms is not None]
        return GameRunSummary(
            game_id=self.game_id,
            finished=finished,
            reason=reason,
            steps=len(records),
            completed=sum(1 for r in records if r.success),
            skipped=sum(1 for r in records if r.skipped),
            failed=sum(1 for r in records if not r.success and not r.skipped),
            interventions=self.interventions,
            ui_actions=len(ui),
            ui_success=sum(1 for r in ui if r.success),
            verified_actions=sum(1 for r in ui if r.state_verified),
            retries=sum(r.retry_count for r in records),
            error_codes=dict(errors),
            latency_p95_ms=p95(latencies),
            duration_s=self._clock() - started,
            physical_clicks=sum(r.clicks for r in records),
            extra_clicks=sum(max(0, r.clicks - (r.planned_clicks + r.retry_count)) for r in records),
            latencies_ms=list(latencies),
        )

    def _save_record(self, summary: GameRunSummary | None = None) -> None:
        if self.record_path is None:
            return
        atomic_write_json(self.record_path, {
            "game_id": self.game_id,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "complete": summary is not None,
            "summary": summary.to_dict() if summary is not None else None,
            "steps": [asdict(r) for r in self.records],
        })

    @staticmethod
    def _hand_count_collapsed(pending):
        """只對首幀牌差吻合、接著連兩幀少辨識多張的情況開放唯讀重拍。"""
        if (pending.frames != 3 or pending.suspect is not None or pending.check.draw_candidate is not None
                or len(pending.frame_checks) != 3):
            return False
        first, drop, last = pending.frame_checks
        expected = len(pending.check.before) - 1
        # reuse_row 先核對上一幀的牌種、重複張數及信心，通過後才會回報像素改變。
        # 這只能延長觀察，不能代替 evaluate 的穩定性及指定牌核對。
        return (first.get("reason") == "unstable" and first.get("count") == expected
                and drop.get("row") == "row_pixels_changed" and drop.get("reason") == "invalid"
                and last.get("reason") in ("invalid", "unstable")
                and all(0 < f.get("count", 0) <= expected - 2 for f in (drop, last)))

    @staticmethod
    def _short_transition(pending, snap):
        """補拍兩次都缺牌，末幀雖穩定卻仍屬過場，只允許查結算。"""
        if (snap is None or snap.phase != PHASE_WAITING or not snap.detail.get("transient")
                or snap.detail.get("meld_hand_reused") or snap.detail.get("buttons")
                or snap.detail.get("is_my_turn") is not False or (snap.data or {}).get("is_animating")
                or (snap.data or {}).get("action_buttons") or len(pending.frame_checks) != 5):
            return False
        previous, last = pending.frame_checks[-2:]
        count = last.get("count", 0)
        return (previous.get("reason") in ("invalid", "unstable")
                and last.get("reason") == "observed" and last.get("stable") is True
                and 0 < count <= len(pending.check.before) - 3
                and previous.get("count") == count == snap.detail.get("hand_count"))

    def _settle_discard(self, record, result):
        """在正常觀察中結清上一個動作；成功的快照直接交回主迴圈，不再抓第二張。"""
        pending = result.pending
        start = time.perf_counter()
        deadline = self._clock() + self.advance_timeout
        self._log("discard_pending", step=record.index, action_id=record.action_id,
                  decision_id=result.receipt.decision_id, source=pending.source,
                  roi_ready_ms=pending.roi_ms)
        failures = 0
        recovery = False
        snap = None
        terminal = False
        vision = pending.check.vision
        shadow = getattr(vision, "hand_shadow", None)
        reuse = getattr(vision, "hand_reuse", False)
        if shadow is not None or reuse:
            expected = Counter(pending.check.before)
            expected.subtract([pending.tile])
        if reuse:
            pending.previous_row, pending.expected_row, pending.row_hits = None, expected, 0
            pending.frame_checks = []
        if shadow is not None:
            window = shadow.window("discard", expected, pending.check.minimum)
            diagnostics = []
        while True:
            error = pending.check.guard()
            if error or self._clock() >= deadline:
                error = error or ERR_DISCARD_UNCONFIRMED
                break
            # 不重設暫停代次。跨過暫停、停止或失焦的快照一律作廢。
            if shadow is not None:
                vision.shadow_buffer = []
            poll_start = self._clock()
            observed = time.perf_counter()
            if reuse:
                checks_before = len(pending.frame_checks)
                previous_hits = pending.row_hits
                previous_row = pending.previous_row
                vision.discard_window = pending
            try:
                snap = None
                # 只在張數驟降補拍時加看一幀中央橫幅，不增加正常出牌擷取次數。
                draw_check = getattr(vision, "draw_check", None)
                if recovery and draw_check:
                    try:
                        extra = self.controller.capture()
                        if (extra is not None and not pending.check.guard() and draw_check(extra)
                                and self._clock() < deadline):
                            snap = Snapshot(PHASE_OVER, detail={"round_draw": True},
                                            data={"active_animations": ["anim_round_draw"]})
                    except Exception as exc:
                        self._log("draw_probe_error", error=f"{type(exc).__name__}: {exc}")
                if snap is None and (not recovery or not draw_check or (
                        not pending.check.guard() and self._clock() < deadline)):
                    snap = self._safe_observe()
            finally:
                if reuse:
                    vision.discard_window = None
                    if pending.previous_row is previous_row:
                        pending.previous_row = None  # 擷取失敗時不可跨過缺幀
                    del previous_row
            ready_at = time.perf_counter()
            pending.observe_ms += (ready_at - observed) * 1000
            if reuse and len(pending.frame_checks) == checks_before:
                # 沒有進入辨識或辨識中斷時，保留幀序，避免誤記為未穩定。
                pending.frame_checks.append(dict(path="none", reason="no_snapshot" if snap is None else "other",
                                                 ms=round((ready_at - observed) * 1000, 2)))
            error = pending.check.guard()
            if shadow is not None:
                samples, vision.shadow_buffer = vision.shadow_buffer, None
                cached = not samples and snap is not None and snap.detail.get("meld_hand_reused", False)
                if reuse:
                    cached = cached or pending.row_hits != previous_hits
                diagnostics.append(window.observe(samples[0] if len(samples) == 1 else None,
                                                  cached=cached, interrupted=bool(error)))
                del samples
            if error:
                break
            terminal = snap is not None and snap.phase == PHASE_OVER
            if self._clock() >= deadline:
                error = ERR_DISCARD_UNCONFIRMED
                break
            done, error = pending.evaluate(snap)
            if done:
                error = pending.check.guard() or error
                break
            failures = failures + 1 if snap is None else 0
            if recovery:
                # 不重設原期限，兩張新畫面後一律定案；禁止重點或無限延長。
                if pending.frames >= 5:
                    error = ERR_DISCARD_UNCONFIRMED
                    break
            elif failures >= self.max_observe_failures:
                if not reuse or not self._hand_count_collapsed(pending):
                    error = ERR_DISCARD_UNCONFIRMED
                    break
                recovery = True
                self._log("discard_count_recheck", step=record.index, tile=pending.tile,
                          counts=[f["count"] for f in pending.frame_checks])
            # 僅調整出牌核對的重拍間隔，慢辨識已花掉的時間不重複等待。
            remaining = self.poll_interval - (self._clock() - poll_start)
            if remaining > 0:
                self._sleep(remaining)

        final = pending.publish(error)
        # 取消槓的點擊發生在棄牌前，合併回執仍保留該段耗時。
        prefix_ms = result.receipt.latency_ms - pending.roi_ms
        receipt = final.model_copy(update={"latency_ms": final.latency_ms + prefix_ms,
                                           "started_at": result.receipt.started_at})
        result = replace(result, receipt=receipt, error=error, pending=None)
        resolution = "unconfirmed" if error else pending.resolution
        if pending.trace:
            pending.trace(result, resolution)
        metrics = dict(discard_resolution=resolution, roi_ready_ms=round(pending.roi_ms, 2),
                       observation_ms=round(pending.observe_ms, 2), compare_ms=round(pending.compare_ms, 3),
                       observations=pending.frames, source=pending.source)
        if reuse:
            metrics["hand_row_hits"] = pending.row_hits
            metrics["frame_checks"] = pending.frame_checks
            if recovery and pending.frames > 3:
                metrics["count_recheck_frames"] = pending.frames - 3
            metrics["control_hits"] = sum(f["path"] == "row_controls" for f in pending.frame_checks)
        if shadow is not None:
            metrics["hand_shadow"] = diagnostics
        pending.check.report("vision_discard_unconfirmed" if error else "vision_discard_confirmed",
                             step=record.index, tile=pending.tile, removed=pending.removed,
                             drawn=pending.drawn, reason=error or resolution,
                             confirmation_ms=round((time.perf_counter() - pending.started) * 1000, 2),
                             **metrics)
        record = replace(record, success=receipt.success, state_verified=receipt.state_verified,
                         error=error, latency_ms=receipt.latency_ms, detail={**record.detail, **metrics},
                         turn_ms=record.turn_ms + (time.perf_counter() - start) * 1000)
        # 只有同一觀察代次才准重用，後續正常的重拍與點擊守衛照舊。
        ready = None if error else (snap, pending.check.guard, ready_at)
        # 過場快照會清零 failures。即使局部牌面已穩定，也須以新幀確認終局。
        # 結算只決定是否收尾，不能改寫已發布的失敗回執。
        end_deadline = None
        if (recovery and pending.frames == 5 and error == ERR_DISCARD_UNCONFIRMED
                and pending.suspect is None):
            missing = failures == 5 and all(
                f.get("reason") in ("invalid", "unstable")
                and 0 <= f.get("count", -1) < len(pending.check.before) - 1
                for f in pending.frame_checks[-2:])
            # 攤牌後末幀可能又數到完整張數，但牌面尚未穩定。只開放唯讀終局補查。
            previous, last = pending.frame_checks[-2:]
            expected = len(pending.check.before) - 1
            state = pending.previous_row.state if pending.previous_row is not None else {}
            restored = (failures == 5 and previous.get("reason") in ("invalid", "unstable")
                        and 0 <= previous.get("count", -1) < expected
                        and last.get("path") == "full" and last.get("count") == expected
                        and last.get("reason") == "unstable" and last.get("stable") is False
                        and state.get("is_my_turn") is False and not state.get("action_buttons"))
            if restored:
                self._log("discard_end_candidate", step=record.index, reason="count_restored_unstable",
                          counts=[f.get("count") for f in pending.frame_checks])
            if missing or restored or self._short_transition(pending, snap):
                end_deadline = deadline
        return record, result, ready, terminal, end_deadline

    # ------------------------------------------------------------ 主流程

    def _wait_poll(self, started):
        """僅新鮮等待畫面或首幀待穩定時，將辨識時間算入輪詢週期。"""
        delay = self.poll_interval
        if started is not None and self.paced_poll() and self._observe_failures <= 1:
            delay = max(min(delay, 0.03), delay - (self._clock() - started))
        self._sleep(delay)

    def run(self) -> GameRunSummary:
        started = self._clock()
        reason = "unknown"
        finished = False
        self._log("game_runner_started", max_steps=self.max_steps)
        ready = None

        while True:
            resumed = self.controller.is_paused
            gate = self._wait_until_running()
            if gate is not None:
                reason = gate
                break

            if sum(1 for r in self.records if not r.skipped) >= self.max_steps:
                reason = "max_steps"  # 略過的反應不是動作，不佔步數
                break

            if resumed:
                # 人工處理時間不算進等待畫面前進的期限，也不解鎖同一個動作。
                if self._acted is not None:
                    self._acted.at = self._clock()
                self._idle_since = None
            poll_started = None
            if ready is not None:
                snap, guard, ready_at = ready
                ready = None
                if resumed or guard() is not None:
                    continue
            else:
                self.controller.begin_observation()
                if self.paced_poll is not None:
                    poll_started = self._clock()
                snap = self._safe_observe()
                ready_at = time.perf_counter()
            if not self.controller.observation_current:
                continue
            if snap is None:
                self._observe_failures += 1
                if self._observe_failures >= self.max_observe_failures:
                    self._observe_failures = 0
                    if self.observe_failure_probe is not None:
                        # 只接受唯讀終局證據，不能將探測結果當成新回合或重送先前動作。
                        try:
                            ended = self.observe_failure_probe()
                        except Exception as exc:
                            self._log("settlement_probe_error", error=f"{type(exc).__name__}: {exc}")
                            ended = False
                        if not self.controller.observation_current:
                            continue
                        if ended:
                            self._log("game_over_after_observe_failures", failures=self.max_observe_failures)
                            finished, reason = True, "game_over"
                            break
                    self._pause_for_human(ERR_OBSERVE_FAILED)
                else:
                    self._wait_poll(poll_started)
                continue
            self._observe_failures = 0
            if snap.detail.get("startup_timeout"):
                self._pause_for_human(ERR_OBSERVE_FAILED, stage="initial_observation")
                continue

            if snap.phase == PHASE_OVER:
                finished = True
                reason = "game_over"
                break

            if snap.phase not in ACTION_PHASES:
                # 動畫、短暫掉牌或回合燈閃爍都不能證明上一個動作已完成。
                if not snap.detail.get("transient"):
                    self._acted = None
                    self._attempts.clear()
                now = self._clock()
                if self._idle_since is None:
                    self._idle_since = now
                elif self.idle_timeout is not None and now - self._idle_since >= self.idle_timeout:
                    self._idle_since = None
                    self._pause_for_human(ERR_IDLE_TIMEOUT)
                    continue
                self._wait_poll(poll_started)
                continue
            self._idle_since = None

            fp = snap.fingerprint

            # D2：同一個畫面已經動作過 -> 不重複點擊，等畫面前進
            if self._acted is not None and self._acted.fingerprint == fp:
                if self._acted.expect_change and self._clock() - self._acted.at >= self.advance_timeout:
                    self._pause_for_human(ERR_NOT_ADVANCED, phase=snap.phase)
                else:
                    self._sleep(self.poll_interval)
                continue

            self._attempts[fp] = self._attempts.get(fp, 0) + 1
            attempt = self._attempts[fp]
            if attempt > self.max_step_attempts:
                self.controller.stop()
                reason = "max_attempts"
                self._log("max_attempts", phase=snap.phase, attempts=attempt - 1)
                break

            terminal = False
            end_deadline = None
            if self.click_spans is not None:
                self.click_spans.clear()
            record, result, raised = self._act(snap, len(self.records), attempt)
            if getattr(result, "pending", None) is not None:
                self._acted = _Acted(fp, self._clock(), expect_change=True)
                ready_ms = (result.pending.action_started - ready_at) * 1000
                record, result, ready, terminal, end_deadline = self._settle_discard(record, result)
                record.detail["ready_to_action_ms"] = round(ready_ms, 2)
            if self.click_spans and record.ui_action_executed:
                # 從可用快照起算，包含策略與重拍。多次點擊間的等待歸在操作段。
                first, last = self.click_spans[0][0], self.click_spans[-1][1]
                timing = dict(
                    ready_to_click_ms=round((first - ready_at) * 1000, 2),
                    click_span_ms=round((last - first) * 1000, 2),
                    post_click_ms=round((time.perf_counter() - last) * 1000, 2),
                    physical_calls=len(self.click_spans),
                )
                if (record.action_id or "").startswith("discard_") and "turn_observe_ms" in record.detail:
                    timing["signal_to_click_ms"] = round(
                        record.detail["turn_observe_ms"] + timing["ready_to_click_ms"], 2)
                    for key in ("turn_observe_ms", "turn_frames", "turn_detect_ms", "turn_gap_ms",
                                "turn_capture_ms", "turn_prepare_ms"):
                        if key in record.detail:
                            timing[key] = record.detail[key]
                record.detail.update(timing)
                self._log("click_timing", step=record.index, action_id=record.action_id, **timing)
            self.records.append(record)
            self._save_record()
            self._log(
                "game_step",
                step=record.index, phase=record.phase, action_id=record.action_id,
                success=record.success, skipped=record.skipped, error=record.error,
                attempt=attempt,
            )

            if record.skipped:
                self._acted = _Acted(fp, self._clock(), expect_change=False)
                continue

            if record.success:
                self._acted = _Acted(fp, self._clock(), expect_change=True)
                continue

            # ---- 失敗
            if record.ui_action_executed:
                # 即使驗證逾時或只送出第一下，恢復後也不能再點相同畫面。
                self._acted = _Acted(fp, self._clock(), expect_change=True)
            if self.controller.is_stopped:
                reason = "stopped"
                break

            receipt = getattr(result, "receipt", None)
            must_pause = (
                raised
                or record.ui_action_executed  # D4：已經點過就不自動重點
                or (receipt is not None and receipt.should_stop)
                or record.error in RETRY_TURN_ERRORS
                or self.controller.is_paused
            )
            if must_pause:
                if terminal or self._game_over_after_unverified_action(record, end_deadline):
                    self._log("game_over_after_unverified_action", step=record.index, phase=record.phase,
                              action_id=record.action_id, error=record.error)
                    finished = True
                    reason = "game_over"
                    break
                self._pause_for_human(record.error, count=False, phase=record.phase)
            else:
                self._sleep(self.poll_interval)  # 沒有點擊的失敗：重新觀察後自動再試

        summary = self._summary(finished, reason, started)
        self._save_record(summary)
        if finished:
            self._log("game_finished", EventType.GAME_FINISHED, summary=summary.to_dict())
        else:
            self._log("game_runner_stopped", reason=reason, summary=summary.to_dict())
        return summary


# ------------------------------------------------------------------ D5 回放

def load_game_record(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def describe_record(data: Mapping[str, Any]) -> str:
    lines = [f"game_id={data['game_id']}  complete={data['complete']}  steps={len(data['steps'])}"]
    for s in data["steps"]:
        mark = "skip" if s["skipped"] else ("ok  " if s["success"] else "FAIL")
        lines.append(
            f"#{s['index']:03d} [{mark}] {s['phase']:<9} {s['action_id'] or '-':<14}"
            f" attempt={s['attempt']} error={s['error']}"
        )
    summary = data.get("summary")
    if summary:
        lines.append(
            f"結果：finished={summary['finished']} reason={summary['reason']} "
            f"介入={summary['interventions']} UI動作={summary['ui_actions']} 成功={summary['ui_success']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="讀取 <game_id>.game.json 並列出每一步")
    parser.add_argument("path")
    args = parser.parse_args(argv)
    print(describe_record(load_game_record(args.path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
