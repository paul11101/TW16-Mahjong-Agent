"""Replay seeded simulation records and validate human event-log choices."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from src.rules.game_result import GameResult
from src.rules.rule import RulesetConfig
from .evaluation_game import play_round
from .evaluation_plan import EvaluationGame, make_game_state
from .interfaces import Decision, LegalAction, LegalActions, Observation


class ReplayValidationError(ValueError):
    def __init__(
        self,
        *,
        game_number: int,
        game_id: str,
        seat: int | None,
        step: int,
        message: str,
    ) -> None:
        self.game_number = game_number
        self.game_id = game_id
        self.seat = seat
        self.step = step
        seat_label = f"座位 {seat}" if seat is not None else "座位未知"
        super().__init__(
            f"第 {game_number} 局（{game_id}），{seat_label}，"
            f"步數 {step}：{message}"
        )


def _action_payload(action: LegalAction) -> dict[str, object]:
    return {
        "id": action.id,
        "action": action.action.value,
        "tile": action.tile,
        "tiles": list(action.tiles),
        "kong_type": action.kong_type,
    }


class _RecordPlaybackPolicy:
    def __init__(
        self,
        records: Sequence[Mapping[str, object]],
        *,
        game_number: int,
        game_id: str,
    ) -> None:
        self.records = records
        self.game_number = game_number
        self.game_id = game_id
        self.step = 0

    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision:
        step = self.step
        self.step += 1
        if step >= len(self.records):
            raise ReplayValidationError(
                game_number=self.game_number,
                game_id=self.game_id,
                seat=observation.seat,
                step=step,
                message="重播產生了牌譜中不存在的決策步",
            )

        record = self.records[step]
        seat = observation.seat
        recorded_observation = record.get("observation")
        if (
            not isinstance(recorded_observation, Mapping)
            or recorded_observation.get("seat") != seat
        ):
            raise ReplayValidationError(
                game_number=self.game_number,
                game_id=self.game_id,
                seat=seat,
                step=step,
                message="牌譜座位順序與重播狀態不一致",
            )
        if record.get("decision_id") != str(step):
            raise ReplayValidationError(
                game_number=self.game_number,
                game_id=self.game_id,
                seat=seat,
                step=step,
                message=f"決策步編號不連續，預期 {step}",
            )

        replayed_options = [_action_payload(action) for action in legal_actions]
        if record.get("legal_actions") != replayed_options:
            raise ReplayValidationError(
                game_number=self.game_number,
                game_id=self.game_id,
                seat=seat,
                step=step,
                message="牌譜可選動作與此時重播產生的合法動作清單不一致",
            )

        selected = record.get("action")
        for action in legal_actions:
            if _action_payload(action) == selected:
                return Decision(action, 0.0, "seeded record replay")

        raise ReplayValidationError(
            game_number=self.game_number,
            game_id=self.game_id,
            seat=seat,
            step=step,
            message=f"實選動作 {selected!r} 不在該座位此步的合法動作清單中",
        )


def replay_simulation_game(
    records: Iterable[Mapping[str, object]],
    *,
    config: RulesetConfig | None = None,
    game_number: int = 1,
) -> GameResult:
    """Replay one fixed-seed game and validate every action against live legal options."""
    rows = tuple(records)
    if not rows:
        raise ValueError("simulation replay requires at least one decision record")
    if type(game_number) is not int or game_number < 1:
        raise ValueError("game_number must be a positive integer")

    first = rows[0]
    game_id = first.get("game_id")
    base_seed = first.get("base_seed")
    label = game_id if isinstance(game_id, str) else "<unknown>"
    if type(base_seed) is not int or base_seed < 0:
        raise ReplayValidationError(
            game_number=game_number,
            game_id=label,
            seat=None,
            step=0,
            message="牌譜缺少有效的固定亂數種子",
        )

    state = make_game_state(EvaluationGame(base_seed, 0), config)
    if game_id != state.game_id:
        raise ReplayValidationError(
            game_number=game_number,
            game_id=label,
            seat=None,
            step=0,
            message=f"game_id 與固定種子重播不符，預期 {state.game_id}",
        )
    if any(
        record.get("game_id") != game_id
        or record.get("base_seed") != base_seed
        for record in rows
    ):
        raise ReplayValidationError(
            game_number=game_number,
            game_id=label,
            seat=None,
            step=0,
            message="牌譜混有不同局號或亂數種子的紀錄",
        )

    policy = _RecordPlaybackPolicy(
        rows,
        game_number=game_number,
        game_id=label,
    )
    result = play_round(state, (policy,) * 4, config)
    if policy.step != len(rows):
        extra = rows[policy.step]
        observation = extra.get("observation")
        seat = observation.get("seat") if isinstance(observation, Mapping) else None
        raise ReplayValidationError(
            game_number=game_number,
            game_id=label,
            seat=seat if type(seat) is int else None,
            step=policy.step,
            message="牌譜含有重播結束後多出的決策步",
        )

    metadata = rows[-1].get("game_metadata")
    terminal = metadata.get("terminal") if isinstance(metadata, Mapping) else None
    if (
        not isinstance(terminal, Mapping)
        or terminal.get("decision_count") != len(rows)
        or terminal.get("result") != result.to_dict()
    ):
        observation = rows[-1].get("observation")
        seat = observation.get("seat") if isinstance(observation, Mapping) else None
        raise ReplayValidationError(
            game_number=game_number,
            game_id=label,
            seat=seat if type(seat) is int else None,
            step=len(rows) - 1,
            message="牌譜終局摘要與固定種子重播結果不一致",
        )
    return result


def validate_human_event_log(
    events: Iterable[Mapping[str, object]],
    *,
    game_number: int = 1,
) -> None:
    """Check human choices against logged visible options and the settlement screen.

    Human logs use legal_actions_generated payload.actions, decision_made
    payload.selected_action, and game_finished payload.settlement_screen.final_scores.
    No hidden hand or deterministic wall reconstruction is used for these logs.
    """
    rows = tuple(events)
    if type(game_number) is not int or game_number < 1:
        raise ValueError("game_number must be a positive integer")
    if not rows:
        raise ValueError("human event log requires at least one event")

    first_game_id = rows[0].get("game_id")
    game_id = first_game_id if isinstance(first_game_id, str) else "<unknown>"
    legal_options: dict[str, list[object]] = {}
    decision_step = 0
    finished = False

    for event in rows:
        event_game_id = event.get("game_id")
        event_id = event.get("event_id")
        event_type = event.get("event_type")
        payload = event.get("payload")
        metadata = event.get("metadata")
        if event_game_id != game_id or not isinstance(payload, Mapping):
            raise ReplayValidationError(
                game_number=game_number,
                game_id=game_id,
                seat=None,
                step=decision_step,
                message="事件局號不一致或 payload 格式錯誤",
            )

        if event_type == "legal_actions_generated":
            actions = payload.get("actions")
            if isinstance(event_id, str) and isinstance(actions, list):
                legal_options[event_id] = actions
            continue

        if event_type == "decision_made":
            seat_value = payload.get("seat")
            if not isinstance(seat_value, int) and isinstance(metadata, Mapping):
                seat_value = metadata.get("seat")
            seat = seat_value if type(seat_value) is int else None
            legal_event_id = payload.get("legal_actions_event_id")
            selected = payload.get("selected_action")
            options = legal_options.get(legal_event_id) if isinstance(
                legal_event_id, str
            ) else None
            if not isinstance(options, list) or selected not in options:
                raise ReplayValidationError(
                    game_number=game_number,
                    game_id=game_id,
                    seat=seat,
                    step=decision_step,
                    message="真人桌實選動作不在該步畫面可見選項中",
                )
            decision_step += 1
            continue

        if event_type == "game_finished":
            settlement = payload.get("settlement_screen")
            scores = (
                settlement.get("final_scores")
                if isinstance(settlement, Mapping)
                else None
            )
            if (
                not isinstance(scores, Mapping)
                or {str(seat) for seat in scores} != {"0", "1", "2", "3"}
                or any(type(score) is not int for score in scores.values())
            ):
                raise ReplayValidationError(
                    game_number=game_number,
                    game_id=game_id,
                    seat=None,
                    step=decision_step,
                    message=(
                        "game_finished 缺少有效的 settlement_screen.final_scores"
                    ),
                )
            finished = True

    if not finished:
        raise ReplayValidationError(
            game_number=game_number,
            game_id=game_id,
            seat=None,
            step=decision_step,
            message="事件牌譜缺少 game_finished settlement_screen",
        )
