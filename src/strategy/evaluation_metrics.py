from dataclasses import dataclass
from typing import Sequence

from src.rules.fan_calculator import FanCalculator
from src.rules.game_result import GameResult, WinType
from src.rules.game_state import GameState
from src.rules.rule import RulesetConfig
from src.rules.settlement_calculator import SettlementCalculator
from .evaluation_plan import EvaluationGame

# 配對固定評測設定與 Rules 的單局結算結果
@dataclass(frozen=True)
class EvaluationRecord:
    game: EvaluationGame
    result: GameResult

    # 確認結算結果的莊家與評測設定一致
    def __post_init__(self):
        if self.result.dealer_seat != self.game.dealer:
            raise ValueError("result dealer does not match evaluation game")




# 每次統計同一受測策略，只接收已完成結算的牌局
def summarize_evaluation(records: Sequence[EvaluationRecord]) -> dict[str, int | float]:
    records = tuple(records)
    # 拒絕空資料與重複設定，避免誤報零勝率或重複計數
    if not records:
        raise ValueError("records cannot be empty")
    if len({record.game for record in records}) != len(records):
        raise ValueError("evaluation games must be unique")

    total_score = wins = deal_ins = draws = 0
    for record in records:
        seat, result = record.game.agent_seat, record.result
        # 累計受測座位的增減分，不使用起始總分或候選動作評分
        total_score += result.score_delta[seat]
        # 胡牌包含自摸與他家放槍，多響時每位胡家各算一勝
        wins += int(seat in result.winner_seats)
        draws += int(result.win_type == WinType.DRAW)
        # 一炮多響只計一次放槍；支付他家自摸不算放槍
        deal_ins += int(result.win_type == WinType.DISCARD_WIN and result.loser_seat == seat)

    # 分母包含流局，執行失敗不能當成零分流局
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


def validate_round_scoring_consistency(
    state: GameState,
    result: GameResult,
    config: RulesetConfig | None = None,
) -> None:
    """重新計算台數與點數，驗證單局結算的規則一致性。"""
    config = config or RulesetConfig()
    if set(result.score_delta) != {0, 1, 2, 3}:
        raise ValueError("Score changes must contain seats 0, 1, 2, and 3")
    if sum(result.score_delta.values()) != 0:
        raise ValueError("Score changes must be zero-sum")
    if set(result.scores_dict) != {0, 1, 2, 3}:
        raise ValueError("Final scores must contain seats 0, 1, 2, and 3")
    if result.dealer_seat not in range(4):
        raise ValueError("Result dealer seat must be between 0 and 3")
    if any(
        state.players[seat].score != result.scores_dict[seat]
        for seat in range(4)
    ):
        raise ValueError("Final scores do not match the game state")

    if result.win_type == WinType.DRAW:
        if result.winner_seats or result.loser_seat is not None:
            raise ValueError("A drawn round cannot have winners or a loser")
        if any(result.score_delta.values()):
            raise ValueError("Drawn rounds must not change any scores")
        if result.winner_fan_results:
            raise ValueError("Drawn rounds cannot contain winner fan results")
        return

    if not result.winner_seats:
        raise ValueError("A winning round must contain at least one winner")
    if len(set(result.winner_seats)) != len(result.winner_seats):
        raise ValueError("Winner seats must be unique")
    if result.win_type == WinType.SELF_DRAW:
        if result.loser_seat is not None:
            raise ValueError("A self-draw cannot have a loser")
    else:
        if (
            result.loser_seat not in range(4)
            or result.loser_seat in result.winner_seats
        ):
            raise ValueError("Discard wins require a valid non-winning loser")
        if (
            state.last_discard is None
            or state.last_discard.player_id != result.loser_seat
        ):
            raise ValueError("Discard win loser does not match the last discard")

    if set(result.winner_fan_results) != set(result.winner_seats):
        raise ValueError("Winner fan results must match the winner seats")

    before = {
        seat: result.scores_dict[seat] - result.score_delta[seat]
        for seat in range(4)
    }
    scores = before.copy()
    fan_calculator = FanCalculator()

    for seat in result.winner_seats:
        player = state.players[seat]
        hand = list(player.hand)
        if result.win_type == WinType.DISCARD_WIN and state.last_discard is not None:
            hand.append(state.last_discard.tile_id)

        total_fans, fan_details = fan_calculator.calculate(
            hand,
            winner_seat=seat,
            dealer_seat=result.dealer_seat,
            lian_zhuang=result.lianzhuang_count,
            is_self_draw=result.win_type == WinType.SELF_DRAW,
            melds=player.melds,
            flowers=player.flowers,
            config=config,
        )
        winner_result = result.winner_fan_results.get(seat)
        if winner_result is None:
            raise ValueError(f"Missing fan result for winner seat {seat}")
        if winner_result.total_fans != total_fans:
            raise ValueError(
                f"Winner seat {seat} fan total mismatch: "
                f"recorded={winner_result.total_fans}, recalculated={total_fans}"
            )
        if winner_result.fan_details != tuple(fan_details):
            raise ValueError(
                f"Winner seat {seat} fan details mismatch: "
                f"recorded={winner_result.fan_details}, recalculated={tuple(fan_details)}"
            )

        scores = SettlementCalculator().settle(
            scores,
            winner_seat=seat,
            total_fans=total_fans,
            is_self_draw=result.win_type == WinType.SELF_DRAW,
            loser_seat=result.loser_seat,
        )

    if scores != dict(result.scores_dict):
        raise ValueError(
            f"Settlement mismatch: recorded={dict(result.scores_dict)}, recalculated={scores}"
        )


def summarize_seat_rotations(
    records: Sequence[EvaluationRecord],
) -> dict[str, object]:
    """彙整完整座位輪換循環的得分、勝率、放槍率與自摸率。"""
    records = tuple(records)
    if not records:
        raise ValueError("records cannot be empty")
    if len({record.game for record in records}) != len(records):
        raise ValueError("evaluation games must be unique")

    cycles: dict[int, dict[int, EvaluationRecord]] = {}
    for record in records:
        cycle = cycles.setdefault(record.game.wall_seed, {})
        if record.game.agent_seat in cycle:
            raise ValueError(
                f"duplicate target seat {record.game.agent_seat} "
                f"for wall seed {record.game.wall_seed}"
            )
        cycle[record.game.agent_seat] = record

    incomplete = {
        seed: sorted(set(range(4)) - set(cycle))
        for seed, cycle in cycles.items()
        if set(cycle) != {0, 1, 2, 3}
    }
    if incomplete:
        raise ValueError(f"Incomplete seat rotation cycles: {incomplete}")
    complete_cycles = [cycle for _, cycle in sorted(cycles.items())]
    for seed, cycle in cycles.items():
        opponents = {record.game.opponents for record in cycle.values()}
        dealers = {record.game.dealer for record in cycle.values()}
        if len(opponents) != 1 or len(dealers) != 1:
            raise ValueError(
                f"Seat rotation configuration changes within wall seed {seed}"
            )

    seat_names = ("east", "south", "west", "north")
    seat_breakdown: dict[str, dict[str, int | float]] = {}
    for seat, name in enumerate(seat_names):
        seat_records = [cycle[seat] for cycle in complete_cycles]
        total_score = wins = deal_ins = self_draws = 0
        for record in seat_records:
            result = record.result
            total_score += result.score_delta[seat]
            wins += int(seat in result.winner_seats)
            deal_ins += int(
                result.win_type == WinType.DISCARD_WIN
                and result.loser_seat == seat
            )
            self_draws += int(
                result.win_type == WinType.SELF_DRAW
                and seat in result.winner_seats
            )
        games = len(seat_records)
        seat_breakdown[name] = {
            "games": games,
            "wins": wins,
            "deal_ins": deal_ins,
            "self_draws": self_draws,
            "total_score": total_score,
            "mean_score": total_score / games,
            "win_rate": wins / games,
            "deal_in_rate": deal_ins / games,
            "self_draw_rate": self_draws / games,
        }

    all_records = [
        record
        for cycle in complete_cycles
        for record in cycle.values()
    ]
    total_score = sum(
        record.result.score_delta[record.game.agent_seat]
        for record in all_records
    )
    return {
        "cycles": len(complete_cycles),
        "games": len(all_records),
        "mean_score": total_score / len(all_records),
        "seat_breakdown": seat_breakdown,
    }