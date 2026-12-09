from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from src.common.schemas import ActionType
from src.rules.game_result import GameResult, WinType
from src.rules.game_state import is_basic_win

from .dataset_builder import DecisionRecord
from .evaluation_plan import EvaluationGame


@dataclass(frozen=True)
class EvaluationRecord:
    game: EvaluationGame
    result: GameResult

    def __post_init__(self):
        if self.result.dealer_seat != self.game.dealer:
            raise ValueError("result dealer does not match evaluation game")


def summarize_evaluation(records: Sequence[EvaluationRecord]) -> dict[str, int | float]:
    records = tuple(records)
    if not records:
        raise ValueError("records cannot be empty")
    if len({record.game for record in records}) != len(records):
        raise ValueError("evaluation games must be unique")

    total_score = wins = deal_ins = draws = 0
    for record in records:
        seat = record.game.agent_seat
        result = record.result

        # 只統計受測座位的得分、胡牌與放槍。
        total_score += result.score_delta[seat]
        wins += int(seat in result.winner_seats)
        draws += int(result.win_type == WinType.DRAW)
        deal_ins += int(result.win_type == WinType.DISCARD_WIN and result.loser_seat == seat)

    games = len(records)
    return {
        "games": games,
        "wins": wins,
        "deal_ins": deal_ins,
        "draws": draws,
        "total_score": total_score,
        "mean_score": total_score / games,
        "win_rate": wins / games,
        "deal_in_rate": deal_ins / games,
    }


def discard_tenpai_counts(
    records: Sequence[DecisionRecord], seat: int,
) -> tuple[int, int]:
    """回傳單局同一座位的聽牌維持次數、有效配對數。"""
    # 每局重新配對，過牌和其他座位的決策不會中斷本座的棄牌序列。
    previous = False
    kept = eligible = 0

    for record in records:
        obs = record.observation
        action = record.decision.action
        if obs.seat != seat or action.action != ActionType.DISCARD:
            continue

        # 觀測記的是出牌前手牌，先移除本次實際打出的牌。
        hand = list(obs.hand)
        hand.remove(action.tile)
        melds = obs.melds[seat]

        owned = Counter(hand)
        for meld in melds:
            owned.update(meld)

        # 逐種試補一張；副露計入面子數，也不能補出第五張相同的牌。
        current = any(
            owned[tile] < 4 and is_basic_win(hand + [tile], len(melds))
            for tile in range(34)
        )

        # 上次棄牌後已聽，而且本座還有下一次棄牌，才計入分母。
        if previous:
            eligible += 1
            kept += int(current)
        previous = current

    return kept, eligible