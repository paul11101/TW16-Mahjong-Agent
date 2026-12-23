import random

from src.common.schemas import ActionType

from .interfaces import Decision, LegalAction, LegalActions, Observation
from .public_features import extract_public_features
from .tile_efficiency import ShantenCalculator, best_discard, draw_counts


# 隨機策略，只負責從合法動作中隨機選擇
class RandomPolicy:
    strategy_version = "random_v1"

    # 指定種子時使用獨立亂數源；未指定時保留原本行為
    def __init__(self, *, seed: int | None = None):
        self.rng = random if seed is None else random.Random(seed)

    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        if not legal_actions:
            raise ValueError("legal_actions cannot be empty")
        return Decision(
            action = self.rng.choice(legal_actions),
            score = 0.0,
            reason = "random legal action",
        )


def discard_decision(action: LegalAction, shanten: int, count: int, upper: int | None) -> Decision:
    reason = f"shanten = {shanten}, effective_draws = {count}"
    if upper is not None:
        reason += f", unseen_upper_bound = {upper}"
    return Decision(action, float(-shanten), reason)


# 基本策略，優先胡牌並使用牌效率比較出牌
class BaselinePolicy:
    def __init__(
        self,
        calculator: ShantenCalculator | None = None,
    ):
        # 可以傳入正式或測試用的向聽計算器
        self.calculator = calculator

    # 提供子類別擴充公開資訊的入口
    def _unseen_upper_bounds(
        self,
        observation: Observation,
    ) -> tuple[int, ...] | None:
        # 基本策略不使用公開張數加權
        return None

    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision:
        if not legal_actions:
            raise ValueError("legal_actions cannot be empty")

        # 如果 Rules 提供合法胡牌，優先選擇 WIN
        for action in legal_actions:
            if action.action == ActionType.WIN:
                return Decision(
                    action=action,
                    score=1.0,
                    reason="win is available",
                )

        # 從合法動作中取出所有棄牌選項
        discard_actions = [
            action
            for action in legal_actions
            if action.action == ActionType.DISCARD
        ]

        # 有合法棄牌及向聽計算器時，使用牌效率比較
        if discard_actions and self.calculator is not None:
            # 每次決策只取得一次公開資訊
            unseen = self._unseen_upper_bounds(observation)

            tile, shanten, draws = best_discard(
                observation.hand, (a.tile for a in discard_actions), self.calculator, unseen,
            )
            action = next(a for a in discard_actions if a.tile == tile)
            count, upper = draw_counts(draws, unseen)
            return discard_decision(action, shanten, count, upper if unseen is not None else None)

        # 沒有向聽計算器時，維持原本的第一個合法棄牌
        if discard_actions:
            return Decision(
                action=discard_actions[0],
                score=0.0,
                reason="baseline discard",
            )

        # 不能棄牌但有 PASS 時，選擇 PASS
        for action in legal_actions:
            if action.action == ActionType.PASS:
                return Decision(
                    action=action,
                    score=0.0,
                    reason="baseline pass",
                )

        # 沿用原本保底行為，選擇第一個合法動作
        return Decision(
            action=legal_actions[0],
            score=0.0,
            reason="fallback legal action",
        )


# 公開資訊策略，共用 Baseline 的決策流程
class BaselineV05Policy(BaselinePolicy):
    strategy_version = "baseline_v0.5"

    # 只提供公開資訊，不重寫整個 decide()
    def _unseen_upper_bounds(
        self,
        observation: Observation,
    ) -> tuple[int, ...] | None:
        return extract_public_features(observation).unseen_upper_bounds
