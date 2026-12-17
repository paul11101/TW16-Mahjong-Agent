from dataclasses import replace
from functools import cached_property

from src.common.schemas import ActionType
from .interfaces import CandidateEvaluation, LegalAction, LegalActions, Observation
from .public_features import extract_public_features
from .shanten import MeldShantenCalculator
from .tile_efficiency import (
    best_discard, draw_counts, effective_draws, efficiency_key, evaluate_discard, evaluate_kong,
    evaluate_meld_details, simulate_kong,
)


def quality(item: CandidateEvaluation) -> tuple[int, int, int]:
    if (not item.scorable or item.shanten is None or item.effective_draws is None
            or item.unseen_upper_bound is None):
        raise ValueError(item.reason)
    return efficiency_key(item.shanten, item.effective_draws, item.unseen_upper_bound)


def _action_key(action: LegalAction) -> tuple:
    return action.action, action.tile, action.tiles, action.kong_type


class CandidateScorer:
    """只保留這一手的公開資訊與候選明細，供選牌和說明共用。"""

    def __init__(self, observation: Observation):
        self.observation = observation
        self.unseen = extract_public_features(observation).unseen_upper_bounds
        self.melds = observation.melds[observation.seat]
        fixed = tuple(t for group in self.melds for t in group)
        self.calculator = MeldShantenCalculator(len(self.melds), fixed)
        self._scores: dict[tuple, CandidateEvaluation] = {}

    @cached_property
    def current_shanten(self) -> int:
        return self.calculator.calculate(self.observation.hand)

    def score(self, action: LegalAction) -> CandidateEvaluation:
        # 相同內容可共用運算，輸出仍保留原動作 ID。
        key = _action_key(action)
        if key not in self._scores:
            try:
                self._scores[key] = _score_action(self, action)
            except ValueError as error:
                self._scores[key] = CandidateEvaluation(action_id=action.id, reason=str(error))
        item = self._scores[key]
        return item if item.action_id == action.id else replace(item, action_id=action.id)

    def all(self, actions: LegalActions) -> tuple[CandidateEvaluation, ...]:
        if len({a.id for a in actions}) != len(actions):
            raise ValueError("action ids must be unique")
        return tuple(self.score(a) for a in actions)

    def discard(self, actions: LegalActions, *, detailed: bool) -> tuple[LegalAction, CandidateEvaluation]:
        if detailed:
            action = min(actions, key=lambda a: quality(self.score(a)))
            return action, self.score(action)

        # 不輸出候選時只展開最低向聽的棄牌。
        tile, shanten, draws = best_discard(
            self.observation.hand, (a.tile for a in actions), self.calculator, self.unseen,
        )
        action = next(a for a in actions if a.tile == tile)
        item = _evaluation(action, shanten, draws, self.unseen, "after discard", tile)
        self._scores[_action_key(action)] = item
        return action, item


def _evaluation(
    action: LegalAction, shanten: int, draws: tuple[int, ...], unseen: tuple[int, ...],
    phase: str, next_discard: int | None = None,
) -> CandidateEvaluation:
    count, upper = draw_counts(draws, unseen)
    return CandidateEvaluation(
        action_id=action.id, score=float(-shanten), shanten=shanten,
        effective_draws=count, unseen_upper_bound=upper,
        next_discard=next_discard, scorable=True,
        reason=(f"{phase}, shanten = {shanten}, effective_draws = {count}, "
                f"unseen_upper_bound = {upper}, next_discard = {next_discard}"),
    )


def _score_action(scorer: CandidateScorer, action: LegalAction) -> CandidateEvaluation:
    hand = scorer.observation.hand
    calculator = scorer.calculator
    kind = action.action
    next_discard = None
    if kind == ActionType.WIN:
        return CandidateEvaluation(
            action_id=action.id, score=1.0, scorable=True,
            reason="win is available; terminal action",
        )
    if kind == ActionType.DISCARD:
        if action.tile is None or not 0 <= action.tile < 34:
            raise ValueError("invalid discard tile")
        shanten, draws = evaluate_discard(hand, action.tile, calculator)
        next_discard = action.tile
        phase = "after discard"
    elif kind in (ActionType.CHI, ActionType.PONG):
        shanten, draws, next_discard = evaluate_meld_details(
            hand, action, len(scorer.melds), unseen_upper_bounds=scorer.unseen, fixed=calculator.fixed,
        )
        phase = "after meld and planned discard"
    elif kind == ActionType.KONG:
        remaining, increase = simulate_kong(hand, action, scorer.melds)
        shanten, draws = evaluate_kong(
            remaining, len(scorer.melds) + increase, action.tile, fixed=calculator.fixed,
        )
        phase = f"kong_type = {action.kong_type}, replacement_draw = pending"
    elif kind == ActionType.PASS:
        shanten = scorer.current_shanten
        draws = effective_draws(hand, calculator, current_shanten=shanten)
        phase = "current hand after pass"
    else:
        raise ValueError(f"unsupported scoring action: {kind}")
    return _evaluation(action, shanten, draws, scorer.unseen, phase, next_discard)


def score_candidates(
    observation: Observation, legal_actions: LegalActions,
) -> tuple[CandidateEvaluation, ...]:
    if not isinstance(observation, Observation):
        raise TypeError("observation must be a Strategy Observation")
    actions = tuple(legal_actions)
    if not actions:
        raise ValueError("legal_actions cannot be empty")
    return CandidateScorer(observation).all(actions)
