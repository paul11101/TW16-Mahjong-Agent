from typing import Iterable, Iterator, Protocol

from src.common.schemas import ActionType
from .interfaces import LegalAction, Tile
from .shanten import MeldShantenCalculator, Taiwan16ShantenCalculator, drawable_tiles, winning_tiles


# 定義向聽計算器需要遵守的介面
class ShantenCalculator(Protocol):
    def calculate(self, hand: tuple[Tile, ...]) -> int:
        ...


# 模擬從手牌中打出指定的一張牌
def remove_discard(
    hand: tuple[Tile, ...],
    tile: Tile,
) -> tuple[Tile, ...]:
    # 轉成 list，避免修改原本的手牌
    cards = list(hand)

    if tile not in cards:
        raise ValueError(f"discard tile not in hand: {tile}")

    # 只移除一張相同的牌
    cards.remove(tile)

    return tuple(cards)


# 計算打出指定牌之後的向聽數
def shanten_after_discard(
    hand: tuple[Tile, ...],
    tile: Tile,
    calculator: ShantenCalculator,
) -> int:
    remaining_hand = remove_discard(hand, tile)

    return calculator.calculate(remaining_hand)


# 找出目前手牌的所有有效進張
def effective_draws(
    hand: tuple[Tile, ...],
    calculator: ShantenCalculator,
    current_shanten: int | None = None,
) -> tuple[Tile, ...]:
    # 已經計算過向聽數時，直接沿用結果
    if current_shanten is None:
        current_shanten = calculator.calculate(hand)

    # 已聽牌時只需判斷哪些牌能胡，省去摸牌後的拆牌搜尋。
    fixed = ()
    if isinstance(calculator, Taiwan16ShantenCalculator):
        fixed = calculator.fixed
        if current_shanten == 0 and len(hand) == 3 * calculator.MAX_MELDS + 1:
            return winning_tiles(hand, 5 - calculator.MAX_MELDS, fixed)
    return tuple(
        tile for tile in drawable_tiles(hand, fixed)
        if calculator.calculate(hand + (tile,)) < current_shanten
    )


# 共用棄牌評估，先比較向聽數，再計算有效進張
def iter_best_discard_evaluations(
    hand: tuple[Tile, ...],
    discard_tiles: Iterable[Tile],
    calculator: ShantenCalculator,
) -> Iterator[tuple[Tile, int, tuple[Tile, ...]]]:
    # 同牌只算一次，平手時保留原本的合法動作順序。
    candidates = {}
    for tile in dict.fromkeys(discard_tiles):
        remaining = remove_discard(hand, tile)
        candidates[tile] = remaining, calculator.calculate(remaining)

    if not candidates:
        return
    best = min(shanten for _, shanten in candidates.values())
    for tile, (remaining, shanten) in candidates.items():
        if shanten == best:
            yield tile, shanten, effective_draws(remaining, calculator, shanten)


# 評估打出指定牌後的向聽數與有效進張
def evaluate_discard(
    hand: tuple[Tile, ...],
    tile: Tile,
    calculator: ShantenCalculator,
) -> tuple[int, tuple[Tile, ...]]:
    remaining = remove_discard(hand, tile)
    shanten = calculator.calculate(remaining)
    return shanten, effective_draws(remaining, calculator, current_shanten=shanten)


# 進張種類數與未見張數分開，公開資訊不改變牌形本身。
def draw_counts(draws: tuple[Tile, ...], unseen: tuple[int, ...] | None) -> tuple[int, int]:
    if unseen is None:
        return len(draws), 0
    available = [unseen[t] for t in draws if unseen[t] > 0]
    return len(available), sum(available)


# 所有策略先比向聽，再比未見張數與進張種類，數值越小越好。
def efficiency_key(shanten: int, count: int, upper: int) -> tuple[int, int, int]:
    return shanten, -upper, -count


def best_discard(
    hand: tuple[Tile, ...], tiles: Iterable[Tile], calculator: ShantenCalculator,
    unseen: tuple[int, ...] | None,
) -> tuple[Tile, int, tuple[Tile, ...]]:
    def quality(item):
        _, shanten, draws = item
        return efficiency_key(shanten, *draw_counts(draws, unseen))

    # 完全相同時保留傳入的棄牌順序。
    return min(iter_best_discard_evaluations(hand, tiles, calculator), key=quality)


# 模擬吃碰，只移除自己提供的牌
def simulate_meld(hand: tuple[Tile, ...], action: LegalAction) -> tuple[Tile, ...]:
    if action.tile is None or not 0 <= action.tile < 34:
        raise ValueError("invalid meld target")
    if action.action == ActionType.CHI:
        if len(action.tiles) != 3 or action.tile not in action.tiles:
            raise ValueError("invalid chi sequence")
        used = list(action.tiles)
        used.remove(action.tile)
    elif action.action == ActionType.PONG:
        used = [action.tile, action.tile]
    else:
        raise ValueError("only CHI and PONG are supported")

    cards = list(hand)
    for tile in used:
        if tile not in cards:
            raise ValueError(f"meld tile not in hand: {tile}")
        cards.remove(tile)
    return tuple(cards)


# 評估吃碰後的最佳棄牌，公開資訊只影響平手比較
def evaluate_meld_details(
    hand: tuple[Tile, ...], action: LegalAction, meld_count: int,
    *, unseen_upper_bounds: tuple[int, ...] | None = None, fixed: tuple[Tile, ...] = (),
) -> tuple[int, tuple[Tile, ...], Tile]:
    remaining = simulate_meld(hand, action)
    if not remaining:
        raise ValueError("no tile to discard after meld")
    meld = action.tiles if action.action == ActionType.CHI else (action.tile,) * 3
    calculator = MeldShantenCalculator(meld_count + 1, fixed + meld)
    tile, shanten, draws = best_discard(remaining, sorted(set(remaining)), calculator, unseen_upper_bounds)
    return shanten, draws, tile


# 模擬三種槓牌，回傳剩餘暗牌與新增面子數
def simulate_kong(
    hand: tuple[Tile, ...], action: LegalAction, own_melds: tuple[tuple[Tile, ...], ...],
) -> tuple[tuple[Tile, ...], int]:
    if action.action != ActionType.KONG or action.tile is None or not 0 <= action.tile < 34:
        raise ValueError("invalid kong action")
    if action.kong_type not in ("ming", "an", "jia"):
        raise ValueError("unknown kong type")

    tile = action.tile
    cards = list(hand)
    if action.kong_type == "ming":
        used_count, meld_increase = 3, 1
    elif action.kong_type == "an":
        used_count, meld_increase = 4, 1
    else:
        if (tile, tile, tile) not in own_melds:
            raise ValueError("added kong requires an existing pong")
        used_count, meld_increase = 1, 0

    if cards.count(tile) != used_count:
        raise ValueError("invalid number of tiles for kong")
    for _ in range(used_count):
        cards.remove(tile)
    return tuple(cards), meld_increase


# 槓牌決策和候選說明共用補牌前的向聽數與有效進張。
def evaluate_kong(
    remaining: tuple[Tile, ...], meld_count: int, tile: Tile | None, *, fixed: tuple[Tile, ...] = (),
) -> tuple[int, tuple[Tile, ...]]:
    # 加槓原有的碰已計入副露，同牌固定為四張。
    if tile is not None:
        fixed = tuple(t for t in fixed if t != tile) + (tile,) * 4
    calculator = MeldShantenCalculator(meld_count, fixed)
    shanten = calculator.calculate(remaining)
    draws = effective_draws(remaining, calculator, current_shanten=shanten)
    return shanten, draws
