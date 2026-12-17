from src.common.schemas import ActionType
from .baseline import BaselinePolicy, discard_decision
from .candidate_scoring import CandidateScorer, quality
from .interfaces import Decision, LegalAction, LegalActions, Observation, Tile
from .shanten import MeldShantenCalculator
from .tile_efficiency import evaluate_meld_details, simulate_meld

# 規則與整合端沿用既有匯入路徑。
__all__ = ["MeldEfficiencyPolicy", "MeldShantenCalculator", "evaluate_meld", "evaluate_meld_details", "simulate_meld"]


# 保留原本三個參數與回傳格式
def evaluate_meld(hand: tuple[Tile, ...], action: LegalAction, meld_count: int) -> tuple[int, int, Tile]:
    shanten, draws, tile = evaluate_meld_details(hand, action, meld_count)
    return shanten, len(draws), tile


def choose_meld_or_discard(
    scorer: CandidateScorer, actions: LegalActions, *, detailed: bool = False,
) -> Decision:
    passed = next((a for a in actions if a.action == ActionType.PASS), None)
    melds = [a for a in actions if a.action in (ActionType.CHI, ActionType.PONG)]
    if passed is None or not melds:
        discards = [a for a in actions if a.action == ActionType.DISCARD]
        if not discards:
            return BaselinePolicy().decide(scorer.observation, actions)
        action, item = scorer.discard(discards, detailed=detailed)
        return discard_decision(action, item.shanten, item.effective_draws, item.unseen_upper_bound)

    # 吃碰必須降低向聽，並保留至少一種未見進張。
    best = None
    for action in melds:
        item = scorer.score(action)
        rank = (*quality(item), item.next_discard)
        if item.shanten >= scorer.current_shanten or not item.effective_draws:
            continue
        if best is None or rank < best[0]:
            best = rank, action, item

    if best is None:
        return Decision(
            passed, float(-scorer.current_shanten),
            "pass: meld does not reduce shanten with available effective draws",
        )
    _, action, item = best
    return Decision(
        action, item.score,
        f"meld shanten = {item.shanten}, effective_draws = {item.effective_draws}, "
        f"unseen_upper_bound = {item.unseen_upper_bound}, next_discard = {item.next_discard}",
    )


class MeldEfficiencyPolicy:
    strategy_version = "meld_efficiency_v1"

    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        if not legal_actions:
            raise ValueError("legal_actions cannot be empty")
        for action in legal_actions:
            if action.action == ActionType.WIN:
                return Decision(action, 1.0, "win is available")
        return choose_meld_or_discard(CandidateScorer(observation), legal_actions)
