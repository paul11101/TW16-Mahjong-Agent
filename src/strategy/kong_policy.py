from dataclasses import replace

from src.common.schemas import ActionType
from .candidate_scoring import CandidateScorer, quality
from .interfaces import Decision, LegalActions, Observation
from .meld_policy import choose_meld_or_discard
from .tile_efficiency import evaluate_kong, simulate_kong

__all__ = ["KongEfficiencyPolicy", "evaluate_kong", "simulate_kong"]


class KongEfficiencyPolicy:
    strategy_version = "kong_efficiency_v2"

    def __init__(self, *, include_candidate_scores: bool = False):
        self.include_candidate_scores = include_candidate_scores

    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        if not legal_actions:
            raise ValueError("legal_actions cannot be empty")
        for action in legal_actions:
            if action.action == ActionType.WIN:
                return Decision(action, 1.0, "win is available")

        scorer = CandidateScorer(observation)
        others = [a for a in legal_actions if a.action != ActionType.KONG]
        decision = None
        if others:
            decision = choose_meld_or_discard(scorer, others, detailed=self.include_candidate_scores)
        if (observation.remaining_tiles is not None
                and observation.remaining_tiles > observation.reserved_wall_tiles):
            kongs = [a for a in legal_actions if a.action == ActionType.KONG]
            if kongs:
                decision = self._compare_kongs(scorer, kongs, decision)

        if decision is None:
            raise ValueError("no safe legal action available")
        if self.include_candidate_scores:
            return replace(decision, candidate_evaluations=scorer.all(legal_actions))
        return decision

    @staticmethod
    def _compare_kongs(
        scorer: CandidateScorer, kongs: LegalActions, base: Decision | None,
    ) -> Decision | None:
        # 只比較補牌前的已知牌形，不把未知補牌算進收益。
        best = None
        for action in kongs:
            item = scorer.score(action)
            if not item.scorable or (base is not None and not item.effective_draws):
                continue
            if best is None or quality(item) < quality(best[1]):
                best = action, item

        if best is None:
            return base
        action, item = best
        if base is not None and quality(item) > quality(scorer.score(base.action)):
            return base
        return Decision(
            action, item.score,
            f"kong_type = {action.kong_type}, shanten = {item.shanten}, "
            f"effective_draws = {item.effective_draws}, unseen_upper_bound = {item.unseen_upper_bound}, "
            "replacement_draw = pending",
        )
