"""真實遊戲的回合函式（W8）：只靠畫面，沒有任何「真實狀態」可以對照。

出牌回合：
    VisionObserver 的 Snapshot（已判定輪到自己、暗牌張數符合副露狀態）
    -> 手牌牌 ID（來自視覺）-> 建立最小 GameState
    -> confirm=True：重拍確認手牌一致。操作區未變時可沿用已穩定的牌框，否則重新辨識
       confirm=False：直接用這次的牌框（省一次辨識時間），低信心就暫停
    -> run_discard_turn（決策 + 點擊 + 畫面驗證）

反應回合預設處理畫面可見的胡／過：
    有「胡」按鈕 -> 點胡（遊戲只會在真的能胡時顯示）
    否則有「過」按鈕 -> 點過（不用等遊戲逾時）
    其他（只有吃／碰、沒有過）-> 略過，不點擊
提供 own_melds 時處理單一吃、碰。提供單點操作保護時另支援可確認的槓。
click_reactions=False 時略過反應按鈕。
"""

from __future__ import annotations

import time
from collections import Counter
from functools import partial
from typing import Any, Callable, Iterable
from pathlib import Path

from src.common.schemas import ActionType
from src.control.action_executor import PlannedClicks, RetryPolicy, execute_action
from src.control.button_mapper import ButtonMapper, plan_reaction_click
from src.control.capture import CaptureRegion
from src.control.errors import ERR_CAPTURE_FAILED, ERR_LOW_CONFIDENCE, ERR_STATE_MISMATCH
from src.control.event_log import log_info
from src.control.discard_check import DiscardCheck, PendingDiscard, trusted_turn
from src.control.game_profile import DesktopWinds
from src.control.game_runner import PHASE_MY_TURN, PHASE_REACTION, Snapshot
from src.control.pipeline import EventIds, TurnResult, get_turn_rules_actions, run_discard_turn, to_schema_action
from src.control.vision_kong import CancelKongVerifier, ExpectedKong, KongVerifier, confirmed_button, kong_buttons
from src.control.turn_prep import prepare_turn
from src.control.verifier import ActionVerifier
from src.control.vision_adapter import (
    MIN_MELD_BUTTON_CONFIDENCE,
    boxes_from_buttons,
    boxes_from_cards,
    discard_hand_rows,
    button_action,
    needs_recapture,
)
from src.control.vision_melds import (
    MELD_ACTIONS,
    ExpectedMeld,
    MeldVerifier,
    choose_single_meld,
    response_options,
    read_meld_prompt,
)
from src.rules.game_state import Meld
from src.strategy.action_policy import ActionPolicy
from src.strategy.interfaces import Decision, LegalAction

MELD_BUTTONS = frozenset(kind.value for kind in MELD_ACTIONS)


def pick_reaction_button(actions: Iterable[str]) -> str | None:
    """畫面上有哪些按鈕 -> 要點哪個（win > pass）；沒有可點的回傳 None。"""
    found = set(actions)
    if "win" in found:
        return "win"
    if "pass" in found:
        return "pass"
    return None


def make_vision_turns(
    controller: Any,
    vision: Any,
    mapper: Any,
    guard: Any,
    region: CaptureRegion,
    *,
    game_id: str,
    ids: EventIds,
    logger: Any | None = None,
    policy: Any | None = None,
    foreground_check: Callable[[], bool] | None = None,
    verifier: Any | None = None,
    retry: Any | None = None,
    confirm: bool = True,
    min_confidence: float = 0.6,
    refresh_attempts: int = 3,
    retry_delay: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
    seat: int = 0,
    desktop_winds: DesktopWinds = DesktopWinds(),
    click_reactions: bool = True,
    own_melds: list[Meld] | None = None,
    min_win_confidence: float = 0.75,
    win_cooldown: float = 20.0,
    min_button_x: float = 0.6,
    debug_dir: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    discard_frame_unchanged: Callable[[Any], bool] | None = None,
    trace_discard_reuse: bool = False,
    verify_discard: bool = False,
    defer_discard: bool = False,
    discard_observer: Any | None = None,
    discard_region_guard: Callable[[], bool] | None = None,
    reaction_frame_fn: Callable[[], Any] | None = None,
    single_click: Callable | None = None,
    record_round: bool = False,
    multi_chi: bool = False,
    queue_image=None,
) -> dict[str, Callable[[Snapshot], TurnResult]]:
    """回傳 GameRunner 的 turn_fns。"""
    policy = policy or ActionPolicy(include_candidate_scores=False)
    shared: dict[str, Any] = {"last_win": None, "shots": 0, "unconfirmed_meld": False}
    region_guard = getattr(verifier, "region_guard", None)
    templates = getattr(getattr(vision, "detector", None), "templates", {})
    allow_choices = (multi_chi and confirm and not record_round and own_melds is not None
                     and foreground_check is not None and discard_region_guard is not None
                     and all(str(i) in templates for i in range(34)))
    handle_kong = own_melds is not None and click_reactions and single_click is not None

    def unclear_kong(reason):
        """槓型或可操作狀態不明時不猜測，也不改點過牌。"""
        log_info(logger, ids.next, game_id, "vision_kong_blocked", reason=reason)
        controller.pause()
        return TurnResult(legal_count=0, error=ERR_STATE_MISMATCH)

    def perform_kong(decision, buttons, hand, source, count, decision_id, parent=None):
        """三種槓共用單點、禁止重送和兩幀補牌驗證。"""
        action = decision.action
        expected = ExpectedKong.build(action, hand, own_melds, source)
        check = KongVerifier(
            expected, controller, vision, buttons.frame_size, len(expected.melds),
            min_confidence=max(0.6, min_confidence), attempts=max(6, refresh_attempts),
            poll_interval=retry_delay, sleep=sleep, clock=clock,
            foreground_check=foreground_check, base_verifier=verifier,
        )

        def plan():
            """已排除多組槓，只映射一個按鈕。"""
            click = plan_reaction_click(decision, buttons, region)
            return PlannedClicks(click.frame_points, click.screen_points, detail=click)

        # 點擊或驗證途中若發生例外，也不可在恢復後重送。
        shared["unconfirmed_meld"] = True
        with single_click():
            receipt, planned = execute_action(
                action.id, action.tile, plan, controller, game_id=game_id, decision_id=decision_id,
                schema_action=to_schema_action(action), next_event_id=ids.next, logger=logger,
                parent_event_id=parent, foreground_check=foreground_check, verifier=check, retry=None,
            )
        if receipt.ui_action_executed and receipt.state_verified:
            own_melds[:] = expected.melds
            shared["unconfirmed_meld"] = False
        elif not receipt.ui_action_executed:
            shared["unconfirmed_meld"] = False
        else:
            controller.pause()
        log_info(logger, ids.next, game_id, "vision_kong_result", action_id=action.id,
                 kong_type=action.kong_type, replacement=check.replacement_tile,
                 verified=receipt.state_verified, meld_count=len(own_melds), error=receipt.error_code)
        return TurnResult(legal_count=count, decision=decision, receipt=receipt,
                          plan=planned.detail if planned else None, error=receipt.error_code)

    def stop_on_unconfirmed_meld() -> TurnResult:
        """副露後暗牌未能確認時，暫停並要求重新從乾淨的牌局開始。"""
        controller.pause()
        return TurnResult(legal_count=0, error=ERR_STATE_MISMATCH)

    def can_read_discard() -> bool:
        """補驗證期間重查執行與前景狀態，沿用既有的視窗定位檢查。"""
        return (
            controller.is_running
            and (foreground_check is None or foreground_check())
            and (region_guard is None or region_guard())
        )

    def discard_turn(snap: Snapshot) -> TurnResult:
        if shared["unconfirmed_meld"]:
            return stop_on_unconfirmed_meld()
        data = snap.data
        boxes = boxes_from_cards(data.get("hand_cards", []), vision.last_back)
        tiles = [b.tile for b in boxes]
        state = desktop_winds.make_state(game_id, tiles, seat=seat)
        state.players[seat].melds = list(own_melds or ())
        has_kong = handle_kong and bool(kong_buttons(data))
        has_cancel = any(button_action(b.get("name", "")) == "pass" for b in data.get("action_buttons", ()))
        kong_mapper = None
        if has_kong:
            if not confirmed_button(data, usable(data, vision.last_back)) or any(
                b.confidence < max(0.6, min_confidence) for b in boxes
            ):
                return unclear_kong("turn_button_unconfirmed")
            options = [a for a in get_turn_rules_actions(state, seat) if a.action_type == ActionType.KONG]
            if len(options) != 1 or options[0].kong_type not in ("an", "jia"):
                return unclear_kong("turn_kong_ambiguous")
            
        meld_hand_reused = snap.detail.get("meld_hand_reused", False)
        if has_kong or has_cancel or (confirm and not meld_hand_reused):
            # 沿用前必須已通過多幀確認；仍由 prepare_turn 檢查牌種和張數。
            reuse_blocked_by = None
            if not data.get("is_my_turn"):
                reuse_blocked_by = "turn_indicator_missing"
            elif (data.get("verification") or {}).get("is_stable") is not True:
                reuse_blocked_by = "hand_not_confirmed"
            elif not all(box.confidence >= max(0.6, min_confidence) for box in boxes):
                reuse_blocked_by = "hand_confidence_below_threshold"
            may_reuse = not has_kong and not has_cancel and discard_frame_unchanged is not None and reuse_blocked_by is None
            reused = False

            def confirm_boxes(frame):
                """只在第一次重拍比對原觀察，後續重拍都重新辨識。"""
                nonlocal may_reuse, reused
                if may_reuse and discard_frame_unchanged is not None:
                    may_reuse = False
                    if discard_frame_unchanged(frame):
                        reused = True
                        return boxes
                confirmed = vision.checked_hand_boxes(frame)
                if discard_frame_unchanged is not None and not vision.last_state.get("is_my_turn"):
                    return None  # 重辨識後若已換人，手牌相同也不能出牌。
                return confirmed

            prep_started = time.perf_counter()
            prepared = prepare_turn(
                controller, guard, mapper, controller.capture, confirm_boxes, tiles,
                game_id=game_id, next_event_id=ids.next, logger=logger,
                meld_count=len(state.players[seat].melds),
                max_attempts=refresh_attempts, retry_delay=retry_delay,
                context={"phase": snap.phase}, sleep=sleep,
            )
            if "turn_observe_ms" in snap.detail:
                snap.detail["turn_prepare_ms"] = round((time.perf_counter() - prep_started) * 1000, 2)
            if trace_discard_reuse:
                if may_reuse and prepared.refresh.error == ERR_CAPTURE_FAILED:
                    reuse_blocked_by = "fresh_capture_missing"
                elif reused and (not prepared.ok or prepared.refresh.attempts != 1):
                    reuse_blocked_by = "reused_hand_rejected"
                if reuse_blocked_by is not None:
                    log_info(logger, ids.next, game_id, "hand_refresh_reuse_missed", reason=reuse_blocked_by)
            if prepared.failure is not None:
                return prepared.failure
            if reused and prepared.refresh.attempts == 1:
                log_info(logger, ids.next, game_id, "hand_refresh_reused",
                         reason="unchanged_frame", comparison="hand_row_and_controls",
                         tiles=len(tiles), meld_count=len(state.players[seat].melds))
        else:
            if any(b.confidence < min_confidence for b in boxes):
                controller.pause()
                return TurnResult(legal_count=0, error=ERR_LOW_CONFIDENCE)
            mapper.update(boxes)
            if meld_hand_reused:
                log_info(logger, ids.next, game_id, "hand_refresh_reused",
                         tiles=len(tiles), meld_count=len(state.players[seat].melds))

        if has_kong:
            fresh = vision.last_state
            buttons = usable(fresh, vision.last_back)
            if (not fresh.get("is_my_turn") or not confirmed_button(fresh, buttons)
                    or any(b.confidence < max(0.6, min_confidence) for b in mapper.boxes)):
                return unclear_kong("turn_prompt_changed")
            for observed in (data, fresh):
                raw = observed.get("action_buttons", ())
                kinds = [button_action(b.get("name", "")) for b in raw]
                if Counter(kinds) != Counter(["kong", "pass"] if has_cancel else ["kong"]):
                    return unclear_kong("turn_prompt_incomplete")
                if has_cancel:
                    cancel = raw[kinds.index("pass")]
                    if (cancel.get("enabled", True) is not True or cancel.get("low_confidence")
                            or cancel.get("confidence", 0) < .75):
                        return unclear_kong("cancel_unconfirmed")
            if has_cancel and len([b for b in buttons if b.action == "pass" and b.w > 0 and b.h > 0]) != 1:
                return unclear_kong("cancel_position_unconfirmed")
            kong_mapper = ButtonMapper(frame_size=mapper.frame_size)
            kong_mapper.update(buttons)
        elif has_cancel:
            return unclear_kong("turn_cancel_without_confirmed_kong")
        elif not meld_hand_reused and confirm and (
            (handle_kong and kong_buttons(vision.last_state))
            or any(button_action(b.get("name", "")) == "pass" for b in vision.last_state.get("action_buttons", ()))
        ):
            return unclear_kong("turn_prompt_appeared")

        def decline_kong(decision_id, parent):
            """策略決定棄牌時先單點取消，確認手牌後再由原出牌流程執行。"""
            cancel = Decision(LegalAction("pass", ActionType.PASS), 1.0, "dismiss kong prompt")
            check = CancelKongVerifier(
                tiles, controller, vision, mapper.frame_size, len(own_melds),
                min_confidence=max(.6, min_confidence), attempts=2, poll_interval=retry_delay,
                sleep=sleep, clock=clock, foreground_check=foreground_check, base_verifier=verifier,
            )

            def plan():
                """只允許取消按鈕的單一點擊。"""
                click = plan_reaction_click(cancel, kong_mapper, region)
                return PlannedClicks(click.frame_points, click.screen_points, detail=click)

            shared["unconfirmed_meld"] = True
            with single_click():
                outcome = execute_action(
                    "cancel_kong", None, plan, controller, game_id=game_id, decision_id=decision_id,
                    schema_action=to_schema_action(cancel.action), next_event_id=ids.next,
                    logger=logger, parent_event_id=parent, foreground_check=foreground_check,
                    verifier=check, retry=None,
                )
            if outcome.receipt.state_verified:
                mapper.update(check.boxes)
                shared["unconfirmed_meld"] = False
            else:
                controller.pause()
            return outcome

        def turn_kong(decision, count, decision_id, parent):
            """交由共用流程執行自己回合的暗槓或加槓。"""
            return perform_kong(decision, kong_mapper, tiles, seat, count, decision_id, parent)

        def discard_confirmed(tile: int, *, unstable=False) -> bool:
            """唯讀補驗證，確認已交出回合且只少了一張選定的牌。"""
            started = clock()

            def reject(reason):
                """保留補驗證中止原因，不推測遊戲是否接受。"""
                log_info(logger, ids.next, game_id, "vision_discard_unconfirmed",
                         tile=tile, unstable=unstable, reason=reason,
                         confirmation_ms=round((clock() - started) * 1000, 1))
                return False

            if unstable:
                sleep(retry_delay)
            if not can_read_discard():
                return reject("guard_before_capture")
            frame = controller.capture()
            if frame is None or frame.shape[:2] != (region.height, region.width):
                return reject("first_frame_missing_or_resized")

            # 先拍下兩幀，再做模板比對，避免第二次擷取已經到了自己的下一輪。
            sleep(retry_delay)
            if not can_read_discard():
                return reject("guard_before_second_capture")
            next_frame = controller.capture()
            if next_frame is None or next_frame.shape != frame.shape:
                return reject("second_frame_missing_or_resized")
            confirmation = vision.checked_discard_hand_boxes(frame, next_frame, require_pair=unstable)
            if confirmation is None:
                return reject("hand_or_turn_unconfirmed")
            after, hand_row_reused = confirmation
            if not all(box.confidence >= max(0.6, min_confidence) for box in after):
                return reject("low_confidence")
            if Counter(box.tile for box in after) + Counter((tile,)) != Counter(tiles):
                return reject("unexpected_hand")
            if not can_read_discard():
                return reject("guard_after_detection")
            log_info(logger, ids.next, game_id, "vision_discard_confirmed",
                     tile=tile, unstable=unstable, hand_count_before=len(tiles), hand_count_after=len(after),
                     hand_row_reused=hand_row_reused, confirmation_ms=round((clock() - started) * 1000, 1))
            return True

        def save_poll(frame, index):
            """沿用桌面除錯佇列，保留補驗證原幀供離線重播。"""
            path = Path(debug_dir) / f"{game_id}_discard_{ids.next()}_poll_{index}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if queue_image is not None:
                queue_image(path, frame.copy())
            else:
                import cv2
                ok, encoded = cv2.imencode(".png", frame)
                if not ok:
                    raise OSError("discard frame encoding failed")
                path.write_bytes(encoded.tobytes())
            return path.name

        check = None
        if verify_discard and verifier is not None:
            check = DiscardCheck(
                tiles, controller, vision, region, foreground=foreground_check,
                region_guard=region_guard or discard_region_guard, min_confidence=min_confidence,
                delay=retry_delay, sleep=sleep, clock=clock, observer=discard_observer,
                confirmed_row=(confirm and not meld_hand_reused and not has_kong and not has_cancel
                               and trusted_turn(data) and trusted_turn(vision.last_state)
                               and (data.get("verification") or {}).get("is_stable") is True
                               and (vision.last_state.get("verification") or {}).get("is_stable") is True),
                save_poll=save_poll if debug_dir is not None else None,
                report=partial(log_info, logger, ids.next, game_id),
            )
        return run_discard_turn(
            state, seat, mapper, region, controller,
            check_discard=check,
            pending=PendingDiscard(check, own_melds if own_melds is not None else ())
            if check is not None and defer_discard else None,
            game_id=game_id, ids=ids, logger=logger, policy=policy,
            foreground_check=foreground_check, verifier=verifier, retry=retry,
            discard_confirmed=discard_confirmed, desktop_winds=desktop_winds,
            unstable_discard_confirmed=partial(discard_confirmed, unstable=True),
            button_mapper=kong_mapper, kong_handler=turn_kong if has_kong else None,
            cancel_kong=decline_kong if has_kong and has_cancel else None,
        )

    def usable(state: dict, back: float):
        """原始按鈕 -> ButtonBox。擋掉：信心不夠的「胡」、畫面左半邊的按鈕（牌桌空白處的誤判）。"""
        width = (getattr(mapper, "frame_size", None) or (0, 0))[0]
        raw = []
        for b in state.get("action_buttons", []):
            if b.get("enabled", True) is not True:
                continue
            confidence = float(b.get("confidence", 0.0))
            kind = button_action(b.get("name", ""))
            if kind == "win" and confidence < min_win_confidence:
                continue
            if own_melds is not None and kind in MELD_BUTTONS and confidence < MIN_MELD_BUTTON_CONFIDENCE:
                continue
            x, _, w, _ = b.get("bbox", (0, 0, 0, 0))
            if width and (x + w / 2) * back < min_button_x * width:
                continue  # 真正的按鈕在畫面右側（實測約 0.68～0.87）
            raw.append(b)
        return boxes_from_buttons(raw, back)

    def choose(boxes, data):
        """保持胡優先，副露只交給已啟用的規則與策略評估。"""
        found = {b.action for b in boxes}
        last = shared["last_win"]
        if last is not None and clock() - last < win_cooldown:
            found.discard("win")  # 剛點過胡：之後幾秒是動畫／結算，不再點胡
        chosen = pick_reaction_button(found)
        if record_round and own_melds is not None:
            prompt = read_meld_prompt(data, vision.last_back, seat, len(own_melds), max(0.6, min_confidence))
            if prompt is not None and len(found) == len(boxes):
                decision = choose_single_meld(
                    prompt, found, own_melds, policy, game_id, seat, desktop_winds=desktop_winds,
                    confirmed_kong=handle_kong and confirmed_button(data, boxes), record_round=True,
                )
                if decision is not None:
                    return decision, prompt
            # 無法執行模型選擇時保留規則來源，收集器會排除整局。
        if chosen == "win":
            return Decision(LegalAction("win", ActionType.WIN), 1.0, "vision reaction: click win"), None
        if own_melds is not None and not record_round:
            counts = Counter(box.action for box in boxes)
            visible_melds = {kind for kind in MELD_BUTTONS if counts[kind] == 1}
            allow_kong = handle_kong and confirmed_button(data, boxes)
            if allow_kong:
                visible_melds.add("kong")
            if visible_melds:
                prompt = read_meld_prompt(data, vision.last_back, seat, len(own_melds), min_confidence)
                if prompt is not None:
                    decision = choose_single_meld(
                        prompt, visible_melds, own_melds, policy, game_id, seat, desktop_winds=desktop_winds,
                        confirmed_kong=allow_kong, multi_chi=allow_choices,
                    )
                    if decision is not None and (decision.action.action != ActionType.PASS or chosen):
                        return decision, prompt
        if chosen == "pass":
            return Decision(LegalAction("pass", ActionType.PASS), 1.0, "vision reaction: click pass"), None
        return None, None

    def describe(state: dict) -> list[dict]:
        return [
            {"name": b.get("name"), "confidence": round(float(b.get("confidence", 0.0)), 3),
             "bbox": list(b.get("bbox", ()))}
            for b in state.get("action_buttons", [])
        ]

    def pass_prompt_signature(data, back, *, strict=False):
        """比對棄牌、來源和按鈕，未穩定時要求完整可信的提示。"""
        target = data.get("reaction_target")
        if strict and (
            not target or not 0 <= target["tile"] < 34 or target["player_id"] not in (1, 2, 3)
            or not target.get("confidence", 0) >= .72
            or any(data.get(k) is not False for k in ("is_my_turn", "is_animating", "in_settlement"))
            or data.get("active_animations")
            or any(b.get("low_confidence") or b.get("enabled", True) is not True
                   or not b.get("confidence", 0) >= MIN_MELD_BUTTON_CONFIDENCE
                   for b in data.get("action_buttons", ()))
        ):
            return None
        actions = {box.action for box in usable(data, back)}
        if target is None or "pass" not in actions or not actions & {"chi", "pong", "kong"}:
            return None
        return (target["tile"], target["player_id"]), actions

    def save_debug(frame, boxes, chosen) -> None:
        """存下畫面：紅框 = 要點的按鈕，綠框 = 其他偵測到的按鈕。"""
        if debug_dir is None or frame is None or shared["shots"] >= 30:
            return
        try:
            import cv2
            import numpy as np

            image = np.ascontiguousarray(frame).copy()
            for b in boxes:
                color = (0, 0, 255) if b.action == chosen else (0, 255, 0)
                cv2.rectangle(image, (b.x, b.y), (b.x + b.w, b.y + b.h), color, 3)
                cv2.putText(image, b.action, (b.x, max(b.y - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            shared["shots"] += 1
            folder = Path(debug_dir)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{game_id}_react_{shared['shots']}_{chosen or 'skip'}.png"
            if queue_image is not None:
                queue_image(path, image)
            else:
                cv2.imwrite(str(path), image)
        except Exception:  # noqa: BLE001  除錯用，不能影響流程
            pass

    def valid_ming(data, boxes):
        """明槓必須有唯一按鈕、他家的棄牌及自己持有的三張相同牌。"""
        if not confirmed_button(data, boxes):
            return False
        prompt = read_meld_prompt(data, vision.last_back, seat, len(own_melds), max(0.6, min_confidence))
        return (prompt is not None and prompt.hand.count(prompt.tile) == 3
                and not any(prompt.tile in m.tiles for m in own_melds))

    def reaction_turn(snap: Snapshot) -> TurnResult:
        if shared["unconfirmed_meld"]:
            return stop_on_unconfirmed_meld()
        data = snap.data or {}
        boxes = usable(data, vision.last_back)
        has_kong = handle_kong and bool(kong_buttons(data))
        if has_kong and not any(b.action == "win" for b in boxes) and not valid_ming(data, boxes):
            return unclear_kong("reaction_button_or_target_unconfirmed")
        decision, prompt = choose(boxes, data) if click_reactions else (None, None)
        if decision is None:
            if click_reactions and data.get("action_buttons"):
                log_info(
                    logger, ids.next, game_id, "vision_reaction_skipped",
                    reason="no_clickable_button", buttons=describe(data),
                )
                if debug_dir is not None:
                    save_debug(
                        controller.capture(),
                        boxes_from_buttons(data["action_buttons"], vision.last_back), None,
                    )
            return TurnResult(legal_count=0, skipped=True)

        initial_buttons = sorted(box.action for box in boxes)
        action = decision.action
        chosen = action.action.value
        is_meld = action.action in MELD_ACTIONS
        fast_meld = is_meld and reaction_frame_fn is not None and not kong_buttons(data)
        refresh_info = {}
        if fast_meld:
            started = clock()
        frame = None
        if confirm or is_meld or has_kong:
            # 多幀確認：重拍再辨識一次，按鈕還在才點（避開動畫、一閃而過的誤判）
            for attempt in range(refresh_attempts):
                if attempt:
                    sleep(retry_delay)
                frame = controller.capture()
                if frame is None:
                    return TurnResult(legal_count=0, skipped=True)
                refresh = None
                if fast_meld and discard_region_guard is not None:
                    if not discard_region_guard():
                        return TurnResult(legal_count=0, skipped=True)
                    if not attempt:
                        refresh = vision.refresh_meld(reaction_frame_fn(), frame, data, min_confidence)
                if refresh is not None:
                    # 即使策略沒改變，也不在按鈕移動、消失或新增時沿用快速確認。
                    def layout(state):
                        """比對所有原始框，包含未啟用的按鈕。"""
                        return sorted((b.get("name", ""), tuple(b.get("bbox", ())), b.get("enabled", True))
                                      for b in state.get("action_buttons", ()))

                    if (layout(data) != layout(refresh) or not refresh.get("reaction_target")
                            or refresh.get("is_my_turn") is not False or refresh.get("active_animations")
                            or any(b.get("low_confidence") for b in refresh.get("action_buttons", ()))
                            or sorted(b.action for b in usable(refresh, vision.last_back)) != initial_buttons):
                        log_info(logger, ids.next, game_id, "vision_reaction_unconfirmed",
                                 chosen=chosen, reason="fast_prompt_changed")
                        return TurnResult(legal_count=0, skipped=True)
                    data = refresh
                else:
                    data = vision.detect(frame)
                if fast_meld:
                    refresh_info = dict(fast_meld=refresh is not None,
                                        refresh_ms=round((clock() - started) * 1000, 2))
                if data.get("is_animating") or data.get("in_settlement"):
                    return TurnResult(legal_count=0, skipped=True)
                if not needs_recapture(data):
                    break
            else:
                log_info(logger, ids.next, game_id, "vision_reaction_unconfirmed",
                         chosen=chosen, reason="recapture_requested")
                return TurnResult(legal_count=0, error=ERR_LOW_CONFIDENCE)
            boxes = usable(data, vision.last_back)
            if handle_kong and chosen != "win" and (
                has_kong != bool(kong_buttons(data)) or (has_kong and not valid_ming(data, boxes))
            ):
                return unclear_kong("reaction_prompt_changed")
            fresh, fresh_prompt = choose(boxes, data)
            final_buttons = sorted(box.action for box in boxes)
            if initial_buttons != final_buttons:
                log_info(logger, ids.next, game_id, "vision_reaction_buttons_changed",
                         initial=initial_buttons, refreshed=final_buttons)
            if fresh is None or fresh.action != action or fresh_prompt != prompt:
                log_info(logger, ids.next, game_id, "vision_reaction_unconfirmed", chosen=chosen)
                if has_kong:
                    return unclear_kong("reaction_decision_changed")
                return TurnResult(legal_count=0, skipped=True)

            # RoundRecorder 以物件身分配對實際推論，候選可能在重拍時才完整出現。
            decision, action = fresh, fresh.action

        log_info(
            logger, ids.next, game_id, "vision_reaction", chosen=chosen,
            buttons=describe(data), action_id=action.id, reason=decision.reason,
            **refresh_info,
            **({"target_tile": prompt.tile, "target_player": prompt.player_id} if prompt else {}),
        )

        button_mapper = ButtonMapper(frame_size=getattr(mapper, "frame_size", None))
        button_mapper.update(boxes)
        if action.action == ActionType.KONG:
            return perform_kong(decision, button_mapper, prompt.hand, prompt.player_id,
                                len(boxes), f"decision_{ids.next()}")
        expected = ExpectedMeld.from_action(action, prompt) if is_meld else None
        active_verifier = verifier
        if expected is not None:
            active_verifier = MeldVerifier(
                expected, controller, vision, button_mapper.frame_size, len(own_melds) + 1,
                min_confidence=min_confidence, attempts=max(6, refresh_attempts), poll_interval=retry_delay,
                sleep=sleep, clock=clock, foreground_check=foreground_check, base_verifier=verifier,
                before_frame=frame, keep_frames=debug_dir is not None,
                hand_before=prompt.hand if fast_meld or getattr(vision, "hand_reuse", False) else None,
                proof_state=((snap.data if refresh is not None else data)
                             if getattr(vision, "hand_reuse", False) and action.action == ActionType.PONG
                             else None),
                proof_region=discard_region_guard,
            )

        def plan_fn() -> PlannedClicks:
            plan = plan_reaction_click(decision, button_mapper, region)
            return PlannedClicks(plan.frame_points, plan.screen_points, detail=plan)

        options = ()
        if allow_choices and action.action == ActionType.CHI:
            options = tuple(a for a in response_options(prompt, seat) if a.action == ActionType.CHI)
            if len(options) > 1 and any(
                (state.get("reaction_target") or {}).get("confidence", 0) < .72
                or state.get("active_animations") or state.get("is_my_turn") is not False
                or any(b.get("low_confidence") for b in state.get("action_buttons", ()))
                for state in (snap.data, data)
            ):
                return TurnResult(legal_count=0, skipped=True)

        def resolve_menu():
            """點吃後在兩張新幀核對整份選單，不能沿用開啟前的座標。"""
            from src.control.chi_menu import menu_choices

            previous = None
            started = clock()
            for poll in range(1, 7):
                if not pass_current() or clock() - started > 1.6:
                    return None
                current = controller.capture()
                if current is None or current.shape != frame.shape or not pass_current():
                    return None
                choices = menu_choices(current, templates, prompt.tile, options)
                log_info(logger, ids.next, game_id, "vision_chi_menu", decision_id=decision_id,
                         poll=poll, selected=action.id, choices=[box.choice_id for box in choices])
                if choices and choices == previous and pass_current() and clock() - started <= 1.6:
                    button_mapper.update(boxes, choices)
                    plan = plan_reaction_click(decision, button_mapper, region, legal_actions=options)
                    return PlannedClicks(plan.frame_points, plan.screen_points, detail=plan)
                previous = choices
                if poll < 6:
                    sleep(.045)
            return None

        confirmed_prompt = None

        generation = controller.pause_count

        def pass_current():
            """補驗證不可跨越暫停、失焦或視窗移位。"""
            return (controller.observation_current and controller.pause_count == generation
                    and (foreground_check is None or foreground_check())
                    and (region_guard is None or region_guard())
                    and (discard_region_guard is None or discard_region_guard()))

        def pass_draw_confirmed(fresh):
            """過牌前兩次手牌一致，回合燈亮後的新幀須只在最右多一張。"""
            minimum = max(.6, min_confidence)
            count = 16 - 3 * len(own_melds or ())

            def row(state, back, size):
                """只採用有效且由左至右排列的完整牌列。"""
                cards = state.get("hand_cards") or ()
                boxes = boxes_from_cards(cards, back, margin_as_low=vision.margin_as_low)
                valid = state.get("validity") or {}
                if (len(cards) == len(boxes) == size and valid.get("is_valid") is True
                        and not valid.get("need_recap") and discard_hand_rows(boxes, frame.shape)
                        and all(0 <= b.tile < 34 and b.confidence >= minimum for b in boxes)
                        and all(a.x < b.x for a, b in zip(boxes, boxes[1:]))):
                    return tuple(b.tile for b in boxes)
                return None

            before = row(data, vision.last_back, count)
            if (not before or row(snap.data, vision.last_back, count) != before
                    or (data.get("verification") or {}).get("is_stable") is not True):
                return False
            state = vision.detect(fresh)
            after = row(state, vision.last_back, count + 1)
            # 新摸牌會改變歷史穩定標記。此處僅確認舊提示結束，下一步仍由主迴圈重拍。
            return bool(after and after[:-1] == before and trusted_turn(state)
                        and state.get("in_settlement") is False and not state.get("active_animations")
                        and state.get("action_buttons") == [] and Counter(after)[after[-1]] <= 4)

        def pass_prompt_advanced(*, unstable=False) -> bool:
            """確認舊提示已結束，而且下一輪觀察能分辨新的提示。"""
            nonlocal confirmed_prompt
            if frame is None or not pass_current():
                return False
            if unstable:
                # 使用點擊前已重拍的結果，不再對舊圖跑一次模板。
                previous = pass_prompt_signature(data, vision.last_back, strict=True)
                initial = (snap.data or {}).get("reaction_target") or {}
                if not previous or previous[0] != (initial.get("tile"), initial.get("player_id")):
                    return False
            else:
                if confirmed_prompt is None:
                    old = vision.read_pass_prompt(frame)
                    confirmed_prompt = pass_prompt_signature(*old) if old else None
                previous = confirmed_prompt
            if previous is None or not pass_current():
                return False
            (old_tile, old_player), old_actions = previous
            observed_actions = set(snap.detail.get("buttons") or old_actions)
            observed_target = snap.detail.get("reaction_target")
            # 逾時已有 grace。只有按過後 ROI 仍在變動才多給一次新幀，絕不重點。
            check_draw = False
            for poll in range(1, 3 if unstable else 2):
                if not pass_current():
                    return False
                current_frame = controller.capture()
                if current_frame is None or current_frame.shape != frame.shape or not pass_current():
                    return False
                observation = None if check_draw else vision.read_pass_prompt(current_frame)
                if not pass_current():
                    return False
                current = pass_prompt_signature(*observation, strict=unstable) if observation else None
                reason = getattr(vision, "pass_read_reason", None) or "unidentified"
                new_tile = new_player = None
                new_actions = set()
                if check_draw:
                    reason = "draw_confirmed" if pass_draw_confirmed(current_frame) else "draw_unconfirmed"
                elif current is not None:
                    (new_tile, new_player), new_actions = current
                    target_changed = observed_target is not None and (
                        observed_target["tile"], observed_target["player_id"]
                    ) != (new_tile, new_player)
                    if (old_tile, old_player) == (new_tile, new_player):
                        reason = "same_prompt"
                    elif unstable and (old_tile == new_tile or old_player == new_player):
                        reason = "ambiguous_target"
                    elif not target_changed and (new_actions == old_actions or new_actions == observed_actions):
                        reason = "indistinguishable"
                    else:
                        reason = "advanced"
                elif observation:
                    state = observation[0]
                    if state.get("in_settlement") or state.get("is_my_turn"):
                        reason = "not_reaction"
                    else:
                        reason = "weak_prompt"
                if unstable:
                    image = None
                    if debug_dir and queue_image is not None:
                        # 使用既有背景佇列保存實際補驗證幀，不再抓圖或畫框。
                        path = Path(debug_dir) / f"{game_id}_pass_{decision_id}_poll_{poll}.png"
                        try:
                            queue_image(path, current_frame.copy())
                            image = path.name
                        except Exception as exc:
                            log_info(logger, ids.next, game_id, "debug_image_failed",
                                     image=path.name, error=str(exc))
                    log_info(logger, ids.next, game_id, "vision_pass_poll", decision_id=decision_id,
                             poll=poll, reason=reason, image=image, previous_tile=old_tile,
                             previous_player=old_player, tile=new_tile, player=new_player,
                             buttons=sorted(new_actions))
                if not pass_current():
                    return False
                if unstable and reason == "draw_pending" and poll == 1:
                    check_draw = True
                    continue
                if check_draw:
                    return reason == "draw_confirmed"
                if reason == "advanced":
                    break
                if reason not in ("same_prompt", "animation", "target_unknown", "no_meld_button",
                                  "weak_prompt", "unidentified"):
                    return False
            else:
                return False

            log_info(logger, ids.next, game_id, "vision_pass_prompt_advanced",
                     unstable=unstable, previous_tile=old_tile, previous_player=old_player,
                     previous_buttons=sorted(old_actions),
                     next_tile=new_tile, next_player=new_player, next_buttons=sorted(new_actions))
            return True

        active_retry = None if is_meld else retry
        if chosen == "pass" and active_retry is not None:
            # 逾時後可以繼續驗證，舊座標可能已屬於下一個提示。
            active_retry = RetryPolicy(max_retries=0, grace_wait=active_retry.grace_wait)
        verification_roi = None
        if (
            chosen == "pass" and isinstance(active_verifier, ActionVerifier)
            and any(b.action != "pass" for b in boxes)
        ):
            # 下一個提示可能沿用「過」按鈕，連同已辨識的其他反應按鈕一起比對。
            verification_roi = (
                min(b.x for b in boxes), min(b.y for b in boxes),
                max(b.x + b.w for b in boxes), max(b.y + b.h for b in boxes),
            )
        decision_id = f"decision_{ids.next()}"
        receipt, planned = execute_action(
            action.id, action.tile, plan_fn, controller,
            game_id=game_id, decision_id=decision_id,
            schema_action=to_schema_action(action),
            next_event_id=ids.next, logger=logger,
            foreground_check=pass_current if len(options) > 1 else foreground_check,
            verifier=active_verifier, resolve_choice=resolve_menu if len(options) > 1 else None,
            verification_roi=verification_roi, retry=active_retry,
            already_done=pass_prompt_advanced if chosen == "pass" and frame is not None else None,
            confirm_unstable=(partial(pass_prompt_advanced, unstable=True)
                              if chosen == "pass" and frame is not None else None),
        )
        if expected is not None and receipt.ui_action_executed:
            if receipt.state_verified:
                own_melds.append(expected.meld)
                vision.remember_confirmed_meld(active_verifier.confirmed_frame)
                log_info(logger, ids.next, game_id, "vision_meld_confirmed",
                         action_id=action.id, meld_count=len(own_melds))
            else:
                shared["unconfirmed_meld"] = True
                log_info(logger, ids.next, game_id, "vision_meld_unconfirmed",
                         action_id=action.id, error=receipt.error_code)
                for poll, image in active_verifier.frames:
                    # 已鎖住重送後才寫檔，避免正常出牌等待 PNG 編碼。
                    import cv2

                    path = Path(debug_dir) / f"{game_id}_meld_{decision_id}_poll_{poll}.png"
                    detail = active_verifier.poll_details[poll - 1]
                    if queue_image is not None:
                        queue_image(path, image)
                        detail.update(image=path.name, image_queued=True)
                        continue
                    try:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        ok, encoded = cv2.imencode(".png", image)
                        if not ok:
                            raise OSError("PNG encoding failed")
                        path.write_bytes(encoded.tobytes())
                        detail["image"] = path.name
                    except (OSError, cv2.error) as exc:
                        detail["image_error"] = str(exc)
            for detail in active_verifier.poll_details:
                log_info(logger, ids.next, game_id, "vision_meld_poll",
                         action_id=action.id, decision_id=decision_id, **detail)
        if chosen == "win" and receipt.ui_action_executed:
            shared["last_win"] = clock()
        save_debug(frame, boxes, chosen)
        return TurnResult(
            legal_count=len(boxes), decision=decision, receipt=receipt,
            plan=planned.detail if planned is not None else None, error=receipt.error_code,
        )

    return {PHASE_MY_TURN: discard_turn, PHASE_REACTION: reaction_turn}
