from dataclasses import replace

from src.common.schemas import ActionType
from .candidate_scoring import score_candidates
from .interfaces import CandidateEvaluation, Decision, LegalActions, Observation
from .kong_policy import KongEfficiencyPolicy

SUPPORTED_ACTIONS = frozenset({
    ActionType.WIN, ActionType.DISCARD, ActionType.CHI,
    ActionType.PONG, ActionType.KONG, ActionType.PASS,
})


class ActionPolicy:
    strategy_version = "baseline_v1"

    def __init__(self, *, include_candidate_scores: bool = True):
        self.reaction_policy = KongEfficiencyPolicy(include_candidate_scores=include_candidate_scores)

    @property
    def include_candidate_scores(self) -> bool:
        return self.reaction_policy.include_candidate_scores

    @include_candidate_scores.setter
    def include_candidate_scores(self, value: bool) -> None:
        self.reaction_policy.include_candidate_scores = value

    def score_candidates(self, observation: Observation,
                         legal_actions: LegalActions) -> tuple[CandidateEvaluation, ...]:
        return score_candidates(observation, legal_actions)

    # 胡牌與單一過牌可直接決定，只有需要明細時才另外評分。
    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        actions = tuple(legal_actions)
        decision = self._select_action(observation, actions)
        if decision.candidate_evaluations or not self.include_candidate_scores:
            return decision
        evaluations = self.score_candidates(observation, actions)
        return replace(decision, candidate_evaluations=evaluations)

    # 統一處理胡牌、反應與棄牌，候選分數僅供診斷
    def _select_action(self, observation: Observation, actions: LegalActions) -> Decision:
        if not actions:
            raise ValueError("legal_actions cannot be empty")
        for action in actions:
            if action.action not in SUPPORTED_ACTIONS:
                raise ValueError(f"unsupported decision action: {action.action}")

        for action in actions:
            if action.action == ActionType.WIN:
                return Decision(action=action, score=1.0, reason="win is available")

        if len(observation.melds) != 4:
            raise ValueError("melds must contain four players")
        if not 0 <= observation.seat < 4:
            raise ValueError("invalid player seat")

        # 吃碰槓和棄牌共用同一手的評估，避免輸出候選時重算。
        if any(a.action != ActionType.PASS for a in actions):
            decision = self.reaction_policy.decide(observation, actions)
            return self._check_legal_decision(decision, actions)

        return Decision(action=actions[0], score=0.0, reason="only pass is available")

    @staticmethod
    def _check_legal_decision(decision: Decision, legal_actions: LegalActions) -> Decision:
        if decision.action not in legal_actions:
            raise ValueError("policy selected an action outside legal_actions")
        return decision
