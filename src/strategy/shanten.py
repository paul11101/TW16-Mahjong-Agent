from collections import Counter
from collections.abc import Iterator
from functools import lru_cache

from src.rules.game_state import is_basic_win
from .interfaces import Tile


# 跨 calculate() 共用遞迴結果，限制快取容量避免長時間模擬耗盡記憶體
# max_melds 必須納入快取鍵，確保一般牌型與不同副露數量不會共用錯誤結果
@lru_cache(maxsize=16_384)
def _search(state: bytes, melds: int, pair: int, taatsu: int, max_melds: int) -> int:
    # 跳過開頭數量為零的牌種，保留原牌號來判斷花色。
    tile = len(state) - len(state.lstrip(b"\x00"))
    if tile == len(state):
        usable_taatsu = min(taatsu, max(0, max_melds - melds))
        return max_melds * 2 - melds * 2 - usable_taatsu - pair

    # 每種拆法都先拿走一張，剩下的牌只在本次搜尋中修改。
    cards = bytearray(state)
    cards[tile] -= 1
    best = _search(bytes(cards), melds, pair, taatsu, max_melds)

    # 面子與搭子已滿時，再拆搭子與直接丟掉兩張等價。
    need_taatsu = melds + taatsu < max_melds
    # 對子可以當眼睛或搭子，有第三張時也能組刻子。
    if cards[tile]:
        cards[tile] -= 1
        rest = bytes(cards)
        if not pair:
            best = min(best, _search(rest, melds, 1, taatsu, max_melds))
        if need_taatsu:
            best = min(best, _search(rest, melds, pair, taatsu + 1, max_melds))
        if cards[tile]:
            cards[tile] -= 1
            best = min(best, _search(bytes(cards), melds + 1, pair, taatsu, max_melds))
            cards[tile] += 1
        cards[tile] += 1

    # 字牌不能成順，數牌的相鄰搭子和嵌張不能跨花色。
    if tile < 27:
        rank = tile % 9
        if rank <= 7 and cards[tile + 1]:
            cards[tile + 1] -= 1
            if need_taatsu:
                best = min(best, _search(bytes(cards), melds, pair, taatsu + 1, max_melds))
            if rank <= 6 and cards[tile + 2]:
                cards[tile + 2] -= 1
                best = min(best, _search(bytes(cards), melds + 1, pair, taatsu, max_melds))
                cards[tile + 2] += 1
            cards[tile + 1] += 1
        if need_taatsu and rank <= 6 and cards[tile + 2]:
            cards[tile + 2] -= 1
            best = min(best, _search(bytes(cards), melds, pair, taatsu + 1, max_melds))

    return best


# 只扣除自己手牌與副露，河牌及對手副露的影響由未見張數處理。
def drawable_tiles(hand: tuple[Tile, ...], fixed: tuple[Tile, ...] = ()) -> Iterator[Tile]:
    owned = Counter(hand + fixed)
    return (t for t in range(34) if owned[t] < 4)


# 同一手牌的聽牌檢查與進張評估共用胡張。快取鍵包含副露牌種。
@lru_cache(maxsize=1024)
def winning_tiles(
    hand: tuple[Tile, ...], meld_count: int, fixed: tuple[Tile, ...] = (),
) -> tuple[Tile, ...]:
    cards = list(hand)
    return tuple(t for t in drawable_tiles(hand, fixed) if is_basic_win(cards + [t], meld_count))


class Taiwan16ShantenCalculator:
    MAX_MELDS = 5
    fixed: tuple[Tile, ...] = ()

    def calculate(self, hand: tuple[Tile, ...]) -> int:
        counts = [0] * 34
        for tile in hand:
            if not 0 <= tile <= 41:
                raise ValueError(f"invalid tile id: {tile}")
            if tile < 34:  # 花牌不參與拆牌
                counts[tile] += 1
                if counts[tile] > 4:
                    raise ValueError(f"too many copies of tile: {tile}")

        state = bytes(counts)
        for tile in self.fixed:
            counts[tile] += 1
            if counts[tile] > 4:
                raise ValueError(f"too many copies of tile: {tile}")

        value = _search(state, 0, 0, 0, self.MAX_MELDS)
        if value != 0 or 4 not in counts:
            return value

        # 牌形為聽牌時，排除唯一胡張是第五張同牌的情況。
        cards = tuple(t for t in hand if t < 34)
        if len(cards) == 3 * self.MAX_MELDS + 1:
            return 0 if winning_tiles(cards, 5 - self.MAX_MELDS, self.fixed) else 1
        if len(cards) == 3 * self.MAX_MELDS + 2:
            # 摸牌後至少要能打出一張，留下真正的聽牌。
            for tile in sorted(set(cards), key=counts.__getitem__, reverse=True):
                i = cards.index(tile)
                if self.calculate(cards[:i] + cards[i + 1:]) == 0:
                    return 0
            return 1
        return value


class MeldShantenCalculator(Taiwan16ShantenCalculator):
    def __init__(self, meld_count: int, fixed: tuple[Tile, ...] = ()):
        if not 0 <= meld_count <= 5:
            raise ValueError("meld_count must be between 0 and 5")
        if any(not 0 <= t < 34 for t in fixed):
            raise ValueError("invalid meld tile")
        self.MAX_MELDS = 5 - meld_count
        self.fixed = tuple(fixed)
