"""整合管線：一次出牌／反應回合的共用流程（W3 D5、W4 D1）。

出牌回合：
    GameState -> Observation -> 合法動作 -> 策略決策 -> execute_discard（點擊 + 回執）
反應回合（他家打牌後的 吃碰槓胡過）：
    GameState -> Observation -> 反應動作 -> 策略決策 -> execute_action（1~2 次點擊 + 回執）
    只有 PASS 一個選項時不點擊，記 reaction_skipped。

每一步都寫 JSONL：state_updated -> legal_actions_generated -> decision_made
                  -> action_started -> action_completed / action_failed

不依賴視窗與網頁：牌框／按鈕框由呼叫端提供、滑鼠由 controller 提供，
所以可以直接用假滑鼠測試。實機入口見 test_interface/run_auto_discard.py、run_auto_react.py。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any, Callable

from src.common.events import EventSource, EventType, create_event, event_from_model
from src.common.logger import AppLogger
from src.common.schemas import ActionReceipt, ActionType
from src.common.schemas import Decision as SchemaDecision
from src.common.schemas import LegalAction as SchemaLegalAction
from src.common.schemas import LegalActions as SchemaLegalActions
from src.control.action_executor import PlannedClicks, execute_action
from src.control.button_mapper import ButtonMapper, ClickStep, ReactionPlan, filter_to_visible_buttons, plan_reaction_click
from src.control.capture import CaptureRegion
from src.control.controller import AgentController
from src.control.discard_executor import execute_discard
from src.control.errors import ERR_NO_LEGAL_ACTIONS, ERR_NO_REACTION_TARGET  # noqa: F401
from src.control.game_profile import DesktopWinds
from src.control.tile_mapper import TileMapper
from src.rules.game_state import GameState, is_basic_win
from src.rules.legal_actions import LegalActionGenerator
from src.strategy.adapters import actions_to_legal_actions, game_state_to_observation
from src.strategy.baseline import BaselinePolicy
from src.strategy.interfaces import Decision
from src.strategy.interfaces import LegalAction as StrategyLegalAction


class EventIds:
    """產生遞增的 event id，例如 run_0001。"""

    def __init__(self, prefix: str = "run") -> None:
        self.prefix = prefix
        self._n = 0

    def next(self) -> str:
        self._n += 1
        return f"{self.prefix}_{self._n:04d}"


def to_schema_action(action: StrategyLegalAction) -> SchemaLegalAction:
    """策略模組的 LegalAction -> 共用 schemas 的 LegalAction（給事件與回執使用）。"""
    if action.tiles:
        tile_ids = list(action.tiles)
    elif action.tile is not None:
        tile_ids = [action.tile]
    else:
        tile_ids = []

    parameters = {"kong_type": action.kong_type} if action.kong_type else {}

    return SchemaLegalAction(
        action_id=action.id,
        action_type=action.action,
        tile_ids=tile_ids,
        target_tile_id=action.tile if action.action == ActionType.CHI else None,
        parameters=parameters,
    )


@dataclass(frozen=True)
class TurnResult:
    """一回合的結果。

    沒有合法動作時 decision / receipt / plan 都是 None，error 有值。
    skipped=True：只有 PASS 可選，依規則不點擊（不算一次 UI 動作，不進操作成功率分母）。
    plan：出牌是 ClickPlan，反應是 ReactionPlan。
    """

    legal_count: int
    decision: Decision | None = None
    receipt: ActionReceipt | None = None
    plan: Any = None
    error: str | None = None
    skipped: bool = False
    pending: Any | None = None  # 只在真人桌出牌等待下一次正常觀察時存在

    @property
    def success(self) -> bool:
        return self.receipt is not None and self.receipt.success


def _log(logger: AppLogger | None, event, message: str) -> None:
    if logger is not None:
        logger.log_event(event, console_message=message)


def _log_state(logger, game_id: str, ids: EventIds, payload: dict[str, Any]):
    event = create_event(
        event_id=ids.next(),
        game_id=game_id,
        event_type=EventType.STATE_UPDATED,
        source=EventSource.RULES,
        payload=payload,
    )
    _log(logger, event, "State updated.")
    return event


def _log_legal(logger, game_id: str, ids: EventIds, state_event_id: str, legal) -> str:
    legal_event_id = ids.next()
    event = event_from_model(
        event_id=legal_event_id,
        game_id=game_id,
        event_type=EventType.LEGAL_ACTIONS_GENERATED,
        source=EventSource.RULES,
        model=SchemaLegalActions(
            game_id=game_id,
            event_id=legal_event_id,
            state_event_id=state_event_id,
            actions=[to_schema_action(a) for a in legal],
        ),
        parent_event_id=state_event_id,
    )
    _log(logger, event, f"{len(legal)} legal actions.")
    return legal_event_id


def _decide_and_log(policy, observation, legal, *, game_id, ids, legal_event_id, logger):
    decision = policy.decide(observation, legal)
    selected_schema = to_schema_action(decision.action)
    decision_id = f"decision_{ids.next()}"
    decision_event_id = ids.next()
    event = event_from_model(
        event_id=decision_event_id,
        game_id=game_id,
        event_type=EventType.DECISION_MADE,
        source=EventSource.STRATEGY,
        model=SchemaDecision(
            decision_id=decision_id,
            game_id=game_id,
            event_id=decision_event_id,
            legal_actions_event_id=legal_event_id,
            selected_action=selected_schema,
            candidate_scores=list(decision.candidate_scores),
            confidence=min(max(decision.score, 0.0), 1.0),
            reason=decision.reason,
            strategy_version=getattr(policy, "strategy_version", "baseline_v0"),
            approved_for_execution=True,
        ),
        parent_event_id=legal_event_id,
        metadata={"candidate_evaluations": [asdict(item) for item in decision.candidate_evaluations]},
    )
    _log(logger, event, f"Decision: {decision.action.id}")
    return decision, selected_schema, decision_id, decision_event_id


# ------------------------------------------------------------------ 出牌

def run_discard_turn(
    state: GameState,
    seat: int,
    mapper: TileMapper,
    region: CaptureRegion,
    controller: AgentController,
    *,
    game_id: str,
    ids: EventIds,
    logger: AppLogger | None = None,
    policy=None,
    foreground_check: Callable[[], bool] | None = None,
    verifier: Any | None = None,
    retry: Any | None = None,
    already_done: Callable[[], bool] | None = None,
    discard_confirmed: Callable[[int], bool] | None = None,
    unstable_discard_confirmed: Callable[[int], bool] | None = None,
    check_discard: Callable[[int, str], str | None] | None = None,
    pending: Any | None = None,
    button_mapper: ButtonMapper | None = None,
    remaining_tiles_known: bool = True,
    desktop_winds: DesktopWinds | None = None,
    kong_handler: Callable[..., TurnResult] | None = None,
    cancel_kong: Callable | None = None,
) -> TurnResult:
    """跑一次自己回合（出牌；有傳 button_mapper 時也支援自摸胡與槓）。失敗也會留下回執與 JSONL，不會直接拋錯。

    button_mapper 為 None：只提供出牌（舊行為）。
    有傳：胡、槓只有「按鈕可點」才會成為候選；選到胡／槓時走按鈕點擊（多組槓會先點按鈕再選組合）。
    純截圖未辨識剩餘牌數時，傳 remaining_tiles_known=False，策略與日誌都記為未知。
    桌面入口可提供 desktop_winds，觀測與日誌會使用當局已確認的風位。
    unstable_discard_confirmed 僅處理桌面出牌已變化但尚未穩定的畫面。
    discard_confirmed 若有提供，只在出牌時以策略選定的牌種做逾時補驗證。
    """
    policy = policy or BaselinePolicy()
    hand = list(state.players[seat].hand)
    observation = game_state_to_observation(state, seat=seat)
    if desktop_winds is not None:
        observation = desktop_winds.apply_to(observation)
    elif not remaining_tiles_known:
        observation = replace(observation, remaining_tiles=None)

    payload = {
        "seat": seat,
        "current_turn": state.current_turn,
        "hand": hand,
        "wall_count": observation.remaining_tiles,
    }
    if desktop_winds is not None:
        payload.update(seat_wind=observation.seat_wind, round_wind=observation.round_wind)
    state_event = _log_state(logger, game_id, ids, payload)

    # 規則模組在沒有可打的牌時會拋 ValueError，視同沒有合法動作
    try:
        rules_actions = get_turn_rules_actions(state, seat)
    except ValueError as exc:
        if logger is not None:
            logger.warning(f"沒有可執行的合法動作：{exc}")
        return TurnResult(legal_count=0, error=ERR_NO_LEGAL_ACTIONS)

    all_legal = actions_to_legal_actions(rules_actions)
    legal = filter_turn_actions(all_legal, button_mapper)
    if len(legal) < len(all_legal) and logger is not None:
        dropped = [a.id for a in all_legal if a not in legal]
        logger.info(f"自己回合有動作點不到（沒有可點的按鈕），已排除：{dropped}")
    if not legal:
        if logger is not None:
            logger.warning("沒有可執行的合法動作")
        return TurnResult(legal_count=0, error=ERR_NO_LEGAL_ACTIONS)

    legal_event_id = _log_legal(logger, game_id, ids, state_event.event_id, legal)
    decision, selected_schema, decision_id, decision_event_id = _decide_and_log(
        policy, observation, legal,
        game_id=game_id, ids=ids, legal_event_id=legal_event_id, logger=logger,
    )

    # 桌面槓需單點及補牌驗證。測試網頁仍沿用原本的按鈕與選組流程。
    if kong_handler is not None and decision.action.action == ActionType.KONG:
        if decision.action not in legal:
            raise ValueError("槓牌決策不在已確認的合法選項內")
        return kong_handler(decision, len(legal), decision_id, decision_event_id)

    if ActionType(decision.action.action) == ActionType.DISCARD:
        # 桌面「取消槓」是執行棄牌前的 UI 步驟，並非模型另選一次過牌。
        prefix = None
        if cancel_kong is not None:
            if decision.action not in legal:
                raise ValueError("取消槓前的出牌決策不在合法候選內")
            prefix, planned = cancel_kong(decision_id, decision_event_id)
            if not prefix.state_verified:
                return TurnResult(legal_count=len(legal), receipt=prefix,
                                  plan=planned.detail if planned else None, error=prefix.error_code)
        tile = decision.action.tile
        confirm_action = already_done
        if discard_confirmed is not None and tile is not None:
            confirm_action = partial(discard_confirmed, tile)
        receipt, plan = execute_discard(
            decision, mapper, region, controller,
            game_id=game_id, decision_id=decision_id, schema_action=selected_schema,
            next_event_id=ids.next, logger=logger, parent_event_id=decision_event_id,
            foreground_check=foreground_check, verifier=verifier, retry=retry,
            already_done=confirm_action,
            check_discard=partial(check_discard, tile) if check_discard is not None else None,
            pending=pending,
            confirm_unstable=(partial(unstable_discard_confirmed, tile)
                              if unstable_discard_confirmed is not None and tile is not None else None),
        )
        if prefix is not None:
            # 保留原本的模型決策及兩個真實點擊位置，供追蹤與重複點擊統計。
            steps = planned.detail.steps
            if plan and receipt.ui_action_executed:
                steps += (ClickStep("discard", decision.action.id, plan.frame_point, plan.screen_point),)
            plan = ReactionPlan(decision.action.id, steps)
            receipt = receipt.model_copy(update={"latency_ms": prefix.latency_ms + receipt.latency_ms,
                                                 "started_at": prefix.started_at})
    else:
        def plan_fn() -> PlannedClicks:
            click_plan = plan_reaction_click(decision, button_mapper, region, legal_actions=legal)
            return PlannedClicks(click_plan.frame_points, click_plan.screen_points, detail=click_plan)

        receipt, planned = execute_action(
            decision.action.id, decision.action.tile, plan_fn, controller,
            game_id=game_id, decision_id=decision_id, schema_action=selected_schema,
            next_event_id=ids.next, logger=logger, parent_event_id=decision_event_id,
            foreground_check=foreground_check, verifier=verifier, retry=retry,
            already_done=already_done,
        )
        plan = planned.detail if planned is not None else None

    return TurnResult(
        legal_count=len(legal),
        decision=decision,
        receipt=receipt,
        plan=plan,
        error=receipt.error_code,
        pending=pending if pending is not None and pending.source is not None else None,
    )


# ------------------------------------------------------------------ 反應

def get_turn_rules_actions(state: GameState, seat: int):
    """【暫時轉接】GameState -> 規則模組在「自己回合」的動作（出牌、暗槓、加槓、自摸胡）。

    畫面看不出剛摸的是哪張，所以自摸胡的牌用手牌最後一張（只影響動作 id，不影響能不能胡）。
    沒有可打的牌時拋 ValueError（規則模組的行為）。
    """
    player = state.players[seat]
    hand = list(player.hand)
    try:
        can_win = is_basic_win(hand, meld_count=len(player.melds))
    except ValueError:
        can_win = False

    pongs = [m.tiles[0] for m in player.melds if ActionType(m.meld_type) == ActionType.PONG]
    return LegalActionGenerator().get_turn_player_actions(
        hand=hand,
        last_drawn_tile=hand[-1] if hand else None,
        melded_pongs=pongs,
        can_win_self_draw=can_win,
    )


def filter_turn_actions(legal, button_mapper: ButtonMapper | None = None):
    """自己回合：出牌一律保留；胡、槓只有「畫面上按鈕可點」才保留（沒有按鈕資料就不支援）。"""
    enabled = set(button_mapper.enabled_actions()) if button_mapper is not None else set()
    kept = []
    for action in legal:
        kind = ActionType(action.action)
        if kind == ActionType.DISCARD or (
            kind in (ActionType.KONG, ActionType.WIN) and kind.value in enabled
        ):
            kept.append(action)
    return kept

def get_reaction_rules_actions(state: GameState, seat: int):
    """GameState -> 規則模組的反應動作（吃碰槓胡過）。

    優先使用規則模組的 GameState.get_reaction_actions（含過水與可否榮和）；
    舊版 GameState 沒有這個方法時，退回整合端自己湊參數的暫代版本（不含過水）。
    沒有他家打出的牌時拋 ValueError。
    """
    getter = getattr(state, "get_reaction_actions", None)
    if getter is not None:
        return getter(seat)

    last = state.last_discard
    if last is None or last.player_id == seat:
        raise ValueError("目前沒有可反應的他家打牌")

    player = state.players[seat]
    hand = list(player.hand)
    target = last.tile_id

    can_win = False
    if 0 <= target < 34:
        try:
            can_win = is_basic_win(hand + [target], meld_count=len(player.melds))
        except ValueError:
            can_win = False

    return LegalActionGenerator().get_response_actions(
        hand=hand,
        target_tile=target,
        is_previous_player=(last.player_id + 1) % 4 == seat,
        can_win_honin=can_win,
    )


def run_reaction_turn(
    state: GameState,
    seat: int,
    mapper: ButtonMapper,
    region: CaptureRegion,
    controller: AgentController,
    *,
    game_id: str,
    ids: EventIds,
    logger: AppLogger | None = None,
    policy=None,
    foreground_check: Callable[[], bool] | None = None,
    step_delay: float = 0.0,
    verifier: Any | None = None,
    retry: Any | None = None,
    already_done: Callable[[], bool] | None = None,
    only_visible_buttons: bool = False,
) -> TurnResult:
    """跑一次反應回合（吃碰槓胡過）。失敗也會留下回執與 JSONL，不會直接拋錯。"""
    policy = policy or BaselinePolicy()
    hand = list(state.players[seat].hand)
    observation = game_state_to_observation(state, seat=seat)
    last = state.last_discard

    state_event = _log_state(
        logger, game_id, ids,
        {
            "seat": seat,
            "current_turn": state.current_turn,
            "hand": hand,
            "wall_count": state.wall_count,
            "last_discard": (
                {"player_id": last.player_id, "tile_id": last.tile_id} if last is not None else None
            ),
        },
    )

    try:
        rules_actions = get_reaction_rules_actions(state, seat)
    except ValueError as exc:
        if logger is not None:
            logger.warning(f"沒有可反應的牌：{exc}")
        return TurnResult(legal_count=0, error=ERR_NO_REACTION_TARGET)

    legal = actions_to_legal_actions(rules_actions)
    if not legal:
        if logger is not None:
            logger.warning("沒有可執行的合法動作")
        return TurnResult(legal_count=0, error=ERR_NO_LEGAL_ACTIONS)

    legal_event_id = _log_legal(logger, game_id, ids, state_event.event_id, legal)

    # 只有 PASS 一個選項：真實遊戲沒有可反應的牌時不會出現按鈕，所以不點擊，記一筆略過
    if all(ActionType(a.action) == ActionType.PASS for a in legal):
        _log(
            logger,
            create_event(
                event_id=ids.next(),
                game_id=game_id,
                event_type=EventType.REACTION_SKIPPED,
                source=EventSource.INTEGRATION,
                payload={"reason": "only_pass", "action_ids": [a.id for a in legal]},
                parent_event_id=legal_event_id,
            ),
            "Reaction skipped: only PASS available.",
        )
        return TurnResult(legal_count=len(legal), skipped=True)

    if only_visible_buttons:
        # 原本規則提供的動作不一定都點得到（例如過水後「胡」按鈕停用）：只從畫面上可點的按鈕中選
        legal, dropped = filter_to_visible_buttons(legal, mapper)
        if dropped and logger is not None:
            logger.warning(f"畫面上不可點的按鈕，已排除動作：{[a.id for a in dropped]}")

    decision, selected_schema, decision_id, decision_event_id = _decide_and_log(
        policy, observation, legal,
        game_id=game_id, ids=ids, legal_event_id=legal_event_id, logger=logger,
    )

    def plan_fn() -> PlannedClicks:
        plan = plan_reaction_click(decision, mapper, region, legal_actions=legal)
        return PlannedClicks(plan.frame_points, plan.screen_points, detail=plan)

    receipt, planned = execute_action(
        decision.action.id,
        decision.action.tile,
        plan_fn,
        controller,
        game_id=game_id,
        decision_id=decision_id,
        schema_action=selected_schema,
        next_event_id=ids.next,
        logger=logger,
        parent_event_id=decision_event_id,
        foreground_check=foreground_check,
        step_delay=step_delay,
        verifier=verifier,
        retry=retry,
        already_done=already_done,
    )

    return TurnResult(
        legal_count=len(legal),
        decision=decision,
        receipt=receipt,
        plan=planned.detail if planned is not None else None,
        error=receipt.error_code,
    )
