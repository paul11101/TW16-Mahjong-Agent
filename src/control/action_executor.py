"""共用動作執行器（W4）：計畫 -> 安全檢查 -> 依序點擊（+ 點擊後驗證 + 有限重試）-> ActionReceipt + JSONL。

出牌（discard_executor）與反應（pipeline.run_reaction_turn）都走這裡。
- 計畫可以有多個點擊（例如「吃」→ 選組合）。
- 每次點擊前都檢查前景視窗與 controller 狀態；失敗也會產生 success=False 的回執，不盲點。
- 傳入 verifier（W4 D3）時，每一步都是：擷取基準幀 -> 點擊 -> 等畫面變化並穩定。
  這一步沒確認就不點下一步；全部步驟都確認，回執才是 success=True、state_verified=True。
  沒有傳 verifier 時行為與 W3 相同（state_verified 固定 False）。
- 已完成部分點擊才失敗（例如第二步被暫停或第一步沒確認）：should_stop=True，
  因為畫面可能停在選單中間，不要自動繼續下一個動作。

有限重試（W4 D4，傳入 retry 才啟用）：
- 只對「單一點擊的動作」且錯誤為 ACTION_TIMEOUT 時才重試。
- 逾時後先多等 grace_wait 秒，只觀察不點擊；這段時間畫面才變化 = 晚到成功，不重點。
- 仍然沒變化且 retry_count < max_retries，才重新檢查前景／controller，再點一次。
- ACTION_NOT_STABLE / FRAME_SIZE_CHANGED / CAPTURE_FAILED / WINDOW_NOT_FOREGROUND、
  以及兩步驟做到一半，都不重試。
- 重試次數記在回執 retry_count；每次觀察（initial / grace / retry）都寫進事件 metadata。

錯誤碼集中在 src/control/errors.py；這裡仍 re-export，舊的 import 路徑不會壞。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, NamedTuple

from src.common.events import EventSource, EventType, create_event, event_from_model
from src.common.logger import AppLogger
from src.common.schemas import ActionReceipt
from src.common.schemas import LegalAction as SchemaLegalAction
from src.control.button_mapper import (
    ButtonDisabledError,
    ButtonNotFoundError,
    ButtonOutOfFrameError,
    ChoiceNotFoundError,
)
from src.control.controller import AgentController
from src.control.errors import (  # noqa: F401  (ERR_* 供其他模組 import)
    ERR_ACTION_NOT_STABLE,
    ERR_ACTION_TIMEOUT,
    ERR_DISCARD_UNCONFIRMED,
    ERR_BUTTON_DISABLED,
    ERR_BUTTON_NOT_FOUND,
    ERR_BUTTON_OUT_OF_FRAME,
    ERR_CAPTURE_FAILED,
    ERR_CHOICE_NOT_FOUND,
    ERR_CONTROLLER_NOT_RUNNING,
    ERR_FRAME_SIZE_CHANGED,
    ERR_MAPPING,
    ERR_TILE_NOT_FOUND,
    ERR_TILE_OUT_OF_FRAME,
    ERR_UNSUPPORTED_ACTION,
    ERR_WINDOW_NOT_FOREGROUND,
    STOP_ON_VERIFY_ERRORS,
)
from src.control.tile_mapper import (
    Point,
    TileMappingError,
    TileNotFoundError,
    TileOutOfFrameError,
    UnsupportedActionError,
)
from src.control.verifier import Roi, VerifyResult


@dataclass(frozen=True)
class RetryPolicy:
    """有限重試設定。execute_action 的 retry=None 代表完全不重試。"""

    max_retries: int = 1  # 每個動作最多重點幾次
    grace_wait: float = 0.5  # 逾時後、重點之前多觀察幾秒（只看不點）

    def __post_init__(self) -> None:
        if self.max_retries < 0 or self.grace_wait < 0:
            raise ValueError("max_retries 與 grace_wait 不可為負數")


def _game_confirmed(already_done: Callable[[], bool] | None) -> bool:
    if already_done is None:
        return False
    try:
        return bool(already_done())
    except Exception:  # noqa: BLE001  確認失敗就當作「不確定」，走原本的重試流程
        return False


def mapping_error_code(exc: TileMappingError) -> str:
    if isinstance(exc, UnsupportedActionError):
        return ERR_UNSUPPORTED_ACTION
    if isinstance(exc, TileNotFoundError):
        return ERR_TILE_NOT_FOUND
    if isinstance(exc, TileOutOfFrameError):
        return ERR_TILE_OUT_OF_FRAME
    if isinstance(exc, ButtonDisabledError):
        return ERR_BUTTON_DISABLED
    if isinstance(exc, ButtonNotFoundError):
        return ERR_BUTTON_NOT_FOUND
    if isinstance(exc, ButtonOutOfFrameError):
        return ERR_BUTTON_OUT_OF_FRAME
    if isinstance(exc, ChoiceNotFoundError):
        return ERR_CHOICE_NOT_FOUND
    return ERR_MAPPING


@dataclass(frozen=True)
class PlannedClicks:
    """要依序點擊的座標；detail 放原本的計畫物件（ClickPlan / ReactionPlan），方便呼叫端取用。"""

    frame_points: tuple[Point, ...]
    screen_points: tuple[Point, ...]
    detail: Any = None

    def __post_init__(self) -> None:
        if not self.screen_points or len(self.frame_points) != len(self.screen_points):
            raise ValueError("frame_points 與 screen_points 必須一樣長且至少一個點")


class ActionOutcome(NamedTuple):
    """execute_action 的回傳；仍可以 `receipt, plan = execute_action(...)` 拆開。"""

    receipt: ActionReceipt
    plan: PlannedClicks | None


class _Refusal(NamedTuple):
    """點擊前安全檢查沒過：錯誤碼、訊息、是否要求整個 Agent 停止。"""

    code: str
    message: str
    stop: bool
    sent: int = 0


def _guard_and_click(
    controller: AgentController,
    verifier: Any | None,
    foreground_check: Callable[[], bool] | None,
    screen_point: Point,
    frame_point: Point,
    *,
    verification_roi: Roi | None = None,
    prefix: str = "",
    recheck: bool = False,
) -> _Refusal | None:
    """前景檢查 -> 擷取基準幀 -> 點擊。全部通過回傳 None；被拒絕回傳 _Refusal（沒有點擊）。

    首次點擊與重試點擊共用這一份，順序固定，避免兩邊行為不一致。
    prefix 用來標示訊息來源，例如重試時傳「重試前，」。
    """
    if foreground_check is not None and not foreground_check():
        # 企劃書：視窗不在前景 -> 停止操作並重定位
        return _Refusal(ERR_WINDOW_NOT_FOREGROUND, f"{prefix}目標視窗不在前景，已拒絕點擊", True)

    if verifier is not None:
        prepared = (
            verifier.prepare(frame_point) if verification_roi is None
            else verifier.prepare(frame_point, roi=verification_roi)
        )
        if not prepared:
            return _Refusal(ERR_CAPTURE_FAILED, f"{prefix}無法擷取畫面，已拒絕點擊", True)

    if recheck and foreground_check is not None and not foreground_check():
        return _Refusal(ERR_WINDOW_NOT_FOREGROUND, "選組前視窗或觀察狀態改變，已拒絕點擊", True)
    if not controller.click(*screen_point):
        interruption = getattr(controller, "last_interruption", None)
        if interruption is not None:
            return _Refusal(
                interruption.code,
                f"{prefix}點擊中斷，已送出 {interruption.sent} 下，狀態={controller.state.value}",
                bool(interruption.sent) or interruption.code == ERR_WINDOW_NOT_FOREGROUND,
                interruption.sent,
            )
        return _Refusal(
            ERR_CONTROLLER_NOT_RUNNING,
            f"{prefix}controller 狀態為 {controller.state.value}，已拒絕點擊",
            False,
        )

    return None


def _verify_discard(result, check, verifier, retry, record, index, pending, tile):
    """桌面出牌只允許唯讀補驗證；所有像素成功路徑都須通過牌差核對。"""
    for phase in ("initial", "grace"):
        timeout = result.error == ERR_ACTION_TIMEOUT
        if timeout:
            source = "timeout" if phase == "initial" and retry is not None else "game_state"
        elif result.error == ERR_ACTION_NOT_STABLE and result.changed:
            source = "discard_state"
        elif result.verified:
            if pending is not None:
                pending.start(tile, phase)
                return result
            source = phase
        else:
            return result

        started = time.perf_counter()
        error = check(source)
        elapsed = (time.perf_counter() - started) * 1000
        if error == ERR_ACTION_TIMEOUT and pending is not None and pending.check.draw_candidate is not None:
            pending.start(tile, source)
            return result  # 不重點、不先發布成功，等待主迴圈核對。
        if error == ERR_ACTION_TIMEOUT and source == "timeout":
            result = verifier.wait(timeout=retry.grace_wait)
            record(result, "grace", index)
            continue
        if error == ERR_DISCARD_UNCONFIRMED and result.error:
            # 補驗證沒有額外證據時，保留原 ROI 失敗類型。
            error = result.error
        final = VerifyResult(result.changed or error is None, error is None, elapsed,
                             0, result.change_ratio, error)
        record(final, "game_state" if timeout else "discard_state", index)
        return final
    return result


def execute_action(
    action_id: str,
    tile: int | None,
    plan_fn: Callable[[], PlannedClicks],
    controller: AgentController,
    *,
    game_id: str,
    decision_id: str,
    schema_action: SchemaLegalAction | None,
    next_event_id: Callable[[], str],
    logger: AppLogger | None = None,
    parent_event_id: str | None = None,
    foreground_check: Callable[[], bool] | None = None,
    step_delay: float = 0.0,
    verifier: Any | None = None,
    verification_roi: Roi | None = None,
    retry: RetryPolicy | None = None,
    already_done: Callable[[], bool] | None = None,
    confirm_unstable: Callable[[], bool] | None = None,
    check_discard: Callable[[str], str | None] | None = None,
    pending: Any | None = None,
    resolve_choice: Callable[[], PlannedClicks | None] | None = None,
) -> ActionOutcome:
    """執行一個動作的所有點擊，回傳 (回執, 點擊計畫)。計畫失敗時第二個值為 None。

    plan_fn 失敗時要拋 TileMappingError（含 ButtonMappingError）。
    step_delay：多步驟點擊之間等待的秒數；有 verifier 時不使用（改用畫面驗證）。
    verifier：src.control.verifier.Verifier（prepare / wait）；None 代表不驗證。
    verification_roi：使用 ActionVerifier 時可指定畫面像素範圍，點擊座標與驗證範圍各自獨立。
    retry：RetryPolicy；None 代表不重試。需要 verifier 才會生效（沒有驗證就不知道要不要重試）。
    confirm_unstable：桌面出牌或過牌的唯讀補驗證，不進入重點流程。
    check_discard：啟用時取代原逾時重試，連一般成功與 grace 都核對實際少牌。
    already_done：遊戲層級確認「這個動作其實已經生效了」（例如重新觀察牌桌，畫面指紋已改變）。
        像素驗證可能漏看（ROI 內剛好沒有明顯變化），這時重點會造成重複點擊；
        重點前先問 already_done，回傳 True 就視為成功、不重點。
    """
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    plan: PlannedClicks | None = None
    clicks_done = 0  # 完成的「步驟」數（重試不增加）
    partial_click = False  # 雙擊只有第一下送出時，仍須計入 UI 動作，但不算步驟完成。
    attempts: list[dict[str, Any]] = []  # 每一次觀察（含 phase），寫進事件 metadata
    step_results: list[VerifyResult] = []  # 每一步最後採用的驗證結果
    retry_count = 0
    late_success = False
    error_code: str | None = None
    error_message: str | None = None
    should_stop = False

    def record(result: VerifyResult, phase: str, step: int) -> None:
        attempts.append({**asdict(result), "phase": phase, "step": step})

    started_event_id = next_event_id()

    # 1. 規劃座標
    try:
        plan = plan_fn()
        if resolve_choice is not None and (len(plan.screen_points) != 1 or verifier is None):
            raise ChoiceNotFoundError("動態選組合需要一個起始點和最終驗證器")
    except TileMappingError as exc:
        plan = None
        error_code = mapping_error_code(exc)
        error_message = str(exc)

    # 2. action_started
    if logger is not None:
        payload: dict[str, Any] = {"action_id": action_id, "tile": tile}
        if plan is not None:
            payload["frame_points"] = [list(p) for p in plan.frame_points]
            payload["screen_points"] = [list(p) for p in plan.screen_points]
            # 相容 W3 的欄位（第一個點）
            payload["frame_point"] = list(plan.frame_points[0])
            payload["screen_point"] = list(plan.screen_points[0])
        logger.log_event(
            create_event(
                event_id=started_event_id,
                game_id=game_id,
                event_type=EventType.ACTION_STARTED,
                source=EventSource.INTEGRATION,
                payload=payload,
                parent_event_id=parent_event_id,
            ),
            console_message=f"Action started: {action_id}",
        )

    # 3. 安全檢查 + 依序點擊（每一步都檢查；有 verifier 時每一步都驗證；單步驟逾時可重試）
    total = len(plan.screen_points) if plan is not None else 0
    if resolve_choice is not None and plan is not None:
        total = 2  # 選單開啟後才能取得第二個座標，任一步失敗都不重送。
    retry_active = retry is not None and verifier is not None
    if plan is not None:
        # 兩步驟動作做到一半畫面可能停在選單中間，所以只有單一點擊的動作才會重試
        can_retry = retry_active and total == 1

        for index in range(total):
            point = plan.screen_points[index]
            if index > 0 and verifier is None and step_delay > 0:
                time.sleep(step_delay)

            refusal = _guard_and_click(
                controller, verifier, foreground_check, point, plan.frame_points[index],
                verification_roi=verification_roi, recheck=resolve_choice is not None,
            )
            if refusal is not None:
                partial_click = refusal.sent > 0
                error_code, error_message = refusal.code, refusal.message
                should_stop = should_stop or refusal.stop
                break

            clicks_done += 1

            if resolve_choice is not None and index == 0:
                started = time.perf_counter()
                try:
                    expanded = resolve_choice()
                except Exception as exc:
                    # 第一下已送出，必須保留失敗回執並停止。
                    expanded = None
                    error_message = f"組合辨識失敗：{type(exc).__name__}: {exc}"
                matched = (expanded is not None and len(expanded.screen_points) == 2
                           and expanded.screen_points[:1] == plan.screen_points
                           and expanded.frame_points[:1] == plan.frame_points
                           and expanded.screen_points[0] != expanded.screen_points[1])
                result = VerifyResult(matched, matched, (time.perf_counter() - started) * 1000,
                                      0, float(matched), None if matched else ERR_CHOICE_NOT_FOUND)
                record(result, "choice_menu", index)
                step_results.append(result)
                if not matched:
                    error_code = ERR_CHOICE_NOT_FOUND
                    error_message = error_message or "未確認指定組合，拒絕第二次點擊"
                    break
                plan = expanded
                continue

            if verifier is None:
                continue

            result = verifier.wait()
            record(result, "initial", index)
            if check_discard is not None:
                initial_ok = result.verified
                result = _verify_discard(result, check_discard, verifier, retry, record, index, pending, tile)
                late_success = not initial_ok and result.verified
                can_retry = False

            aborted = False
            while can_retry and not result.verified and result.error == ERR_ACTION_TIMEOUT:
                # (0) 像素沒看到變化，但遊戲層級已經前進 -> 動作其實生效了，不等、不重點
                if _game_confirmed(already_done):
                    result = VerifyResult(True, True, result.elapsed_ms, result.polls, result.change_ratio)
                    record(result, "game_state", index)
                    late_success = True
                    break

                # (a) 先多等一輪，只觀察不點擊；畫面晚到就算成功，不重點
                late = verifier.wait(timeout=retry.grace_wait)
                record(late, "grace", index)
                result = late
                if late.verified:
                    late_success = True
                    break

                # (b) 只有純逾時才做最後一次牌局確認，零重點額度也可確認畫面已前進。
                if late.error != ERR_ACTION_TIMEOUT:
                    break

                # (b2) 多等的這段時間，遊戲層級已經前進 -> 不重點
                if _game_confirmed(already_done):
                    result = VerifyResult(True, True, late.elapsed_ms, late.polls, late.change_ratio)
                    record(result, "game_state", index)
                    late_success = True
                    break

                if retry_count >= retry.max_retries:
                    break

                # (c) 重點前重新檢查安全條件（與第一次點擊相同）
                refusal = _guard_and_click(
                    controller, verifier, foreground_check, point, plan.frame_points[index],
                    verification_roi=verification_roi, prefix="重試前，",
                )
                if refusal is not None:
                    if refusal.sent:
                        retry_count += 1
                    error_code, error_message = refusal.code, refusal.message
                    should_stop = should_stop or refusal.stop
                    aborted = True
                    break

                retry_count += 1
                result = verifier.wait()
                record(result, "retry", index)

            if aborted:
                break

            # 初次或寬限觀察已看到變化時，只能讀取牌局；不得再送出點擊。
            if (check_discard is None and total == 1 and result.error == ERR_ACTION_NOT_STABLE and result.changed
                    and confirm_unstable is not None):
                check_start = time.perf_counter()
                confirmed = _game_confirmed(confirm_unstable)
                check = VerifyResult(True, confirmed, (time.perf_counter() - check_start) * 1000,
                                     0, result.change_ratio, None if confirmed else result.error)
                record(check, "game_state" if action_id == "pass" else "discard_state", index)
                if confirmed:
                    result = check
                    late_success = True

            step_results.append(result)
            if not result.verified:
                error_code = result.error or ERR_ACTION_TIMEOUT
                error_message = f"點擊後畫面驗證失敗：{result.describe()}"
                if retry_count:
                    error_message += f"（已重試 {retry_count} 次）"
                should_stop = result.error in STOP_ON_VERIFY_ERRORS
                break

    verified = (
        verifier is not None
        and total > 0
        and len(step_results) == total
        and all(v.verified for v in step_results)
    )
    success = plan is not None and clicks_done == total and (verifier is None or verified)

    # 做到一半失敗：畫面可能停在選單中間，要求停止
    if plan is not None and 0 < clicks_done < total:
        should_stop = True
        error_message = f"{error_message}（已完成 {clicks_done}/{total} 次點擊）"

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # 4. 回執
    receipt_event_id = next_event_id()
    receipt = ActionReceipt(
        receipt_id=f"receipt_{receipt_event_id}",
        game_id=game_id,
        event_id=receipt_event_id,
        decision_id=decision_id,
        action=schema_action,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc),
        success=success,
        ui_action_executed=clicks_done > 0 or partial_click,
        state_verified=verified,
        latency_ms=latency_ms,
        retry_count=retry_count,
        error_code=error_code,
        error_message=error_message,
        should_stop=should_stop,
    )

    def emit(receipt):
        """回執只發一次；待核對時須等下一次觀察，不能先寫成功。"""
        if logger is None:
            return
        success = receipt.success
        if success and plan is not None:
            message = "Action completed: click " + ", ".join(str(p) for p in plan.screen_points)
            if late_success:
                message += " (late change, no re-click)"
            if retry_count:
                message += f" (retry {retry_count})"
        else:
            message = f"Action failed: {receipt.error_code}"
            if retry_count:
                message += f" (retry {retry_count})"

        # 回執 schema 不能加欄位，驗證細節與重試資訊放在事件 metadata
        metadata: dict[str, Any] = {}
        if resolve_choice is not None and plan is not None:
            metadata["choice_screen_points"] = [list(p) for p in plan.screen_points]
        if attempts:
            metadata["verification"] = attempts
        if retry_active:
            metadata["retry"] = {
                "max_retries": retry.max_retries,
                "retry_count": retry_count,
                "late_success": late_success,
            }

        logger.log_event(
            event_from_model(
                event_id=receipt_event_id,
                game_id=game_id,
                event_type=EventType.ACTION_COMPLETED if success else EventType.ACTION_FAILED,
                source=EventSource.INTEGRATION,
                model=receipt,
                parent_event_id=started_event_id,
                metadata=metadata or None,
            ),
            console_message=message,
        )

    if pending is not None and pending.source is not None:
        pending.roi_ms = latency_ms
        pending.action_started = t0

        def publish(error):
            """以原始動作開始時間計算完整耗時，保留 initial/grace 的像素證據。"""
            elapsed = (time.perf_counter() - t0) * 1000
            final = receipt.model_copy(update={
                "finished_at": datetime.now(timezone.utc), "latency_ms": elapsed,
                "success": error is None, "state_verified": error is None,
                "error_code": error, "error_message": error,
                "should_stop": error in STOP_ON_VERIFY_ERRORS,
            })
            record(VerifyResult(True, error is None, elapsed - latency_ms, pending.frames,
                                result.change_ratio, error), "discard_state", 0)
            emit(final)
            return final

        pending.publish = publish
        # 僅供管線帶回點擊狀態，還不能寫入任何成功紀錄。
        receipt = receipt.model_copy(update={"success": False, "state_verified": False})
    else:
        emit(receipt)
    return ActionOutcome(receipt, plan)
