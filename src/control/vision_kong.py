"""桌面槓牌的操作前檢查、暗牌差異及副露確認。"""

from collections import Counter
from dataclasses import dataclass

from src.common.schemas import ActionType
from src.control.errors import (
    ERR_ACTION_TIMEOUT, ERR_CAPTURE_FAILED, ERR_CONTROLLER_NOT_RUNNING,
    ERR_FRAME_SIZE_CHANGED, ERR_STATE_MISMATCH, ERR_WINDOW_NOT_FOREGROUND,
)
from src.control.state_guard import check_state
from src.control.verifier import VerifyResult
from src.control.vision_adapter import (
    MIN_MELD_BUTTON_CONFIDENCE, boxes_from_cards, button_action, needs_recapture,
)
from src.control.vision_melds import MeldVerifier
from src.rules.game_state import Meld
from src.strategy.kong_policy import simulate_kong


def kong_buttons(data):
    """保留低信心及重複候選，讓不明確的提示可被攔截。"""
    return [b for b in data.get("action_buttons", ()) if button_action(b.get("name", "")) == "kong"]


def confirmed_button(data, boxes):
    """真人桌槓鈕顯示即代表可用，仍須核對原始狀態、唯一性、位置及穩定度。"""
    raw = kong_buttons(data)
    visible = [b for b in boxes if b.action == "kong" and b.enabled]
    return (
        len(raw) == len(visible) == 1
        and raw[0].get("enabled", True) is True
        and not raw[0].get("low_confidence")
        and raw[0].get("confidence", 0) >= MIN_MELD_BUTTON_CONFIDENCE
        and visible[0].w > 0 and visible[0].h > 0
        and not needs_recapture(data)
        and not data.get("is_animating") and not data.get("in_settlement")
    )


@dataclass(frozen=True)
class ExpectedKong:
    """預先計算補牌前暗牌與預期面子，確認成功前不修改原紀錄。"""

    remaining: tuple[int, ...]
    melds: tuple[Meld, ...]
    tile: int

    @classmethod
    def build(cls, action, hand, own_melds, source):
        """加槓升級原碰並保留來源，其他槓新增一組。"""
        melds = list(own_melds)
        remaining, increase = simulate_kong(
            tuple(hand), action, tuple(tuple(m.tiles) for m in melds),
        )
        if len(melds) + increase > 5:
            raise ValueError("槓後面子數超過五組")
        if not increase:
            index, = [i for i, m in enumerate(melds)
                      if m.meld_type == ActionType.PONG and m.tiles == [action.tile] * 3]
            source = melds[index].from_player
        meld = Meld(meld_type=ActionType.KONG, tiles=[action.tile] * 4,
                    from_player=source, kong_type=action.kong_type)
        if increase:
            melds.append(meld)
        else:
            melds[index] = meld
        if max(Counter([*remaining, *(t for m in melds for t in m.tiles)]).values()) > 4:
            raise ValueError("可見牌張數超過四張")
        return cls(remaining, tuple(melds), action.tile)

    def replacement(self, data, back, threshold):
        """核對指定四張副露和恰好多出的一張補牌。背面或遮擋無法確認時停手。"""
        if (not data.get("is_my_turn") or data.get("is_animating") or data.get("in_settlement")
                or needs_recapture(data) or kong_buttons(data)):
            return None
        exposed = boxes_from_cards(data.get("melds", ()), back, zone="meld")
        target = [b for b in exposed if b.tile == self.tile and b.confidence >= threshold]
        if len(target) != 4 or len({(b.x, b.y) for b in target}) != 4:
            return None
        boxes = boxes_from_cards(data.get("hand_cards", ()), back)
        hand = [b.tile for b in boxes]
        if (len(boxes) != len(data.get("hand_cards", ()))
                or any(b.confidence < threshold for b in boxes)
                or not check_state(hand, hand, meld_count=len(self.melds)).ok):
            return None
        counts = Counter(hand)
        base = Counter(self.remaining)
        if len(hand) != len(self.remaining) + 1 or base - counts:
            return None
        visible = counts + Counter(t for m in self.melds for t in m.tiles)
        if max(visible.values()) > 4:
            return None
        return next(iter(counts - base))


class CancelKongVerifier(MeldVerifier):
    """取消槓提示後連續兩幀仍是同一手牌和我方回合，才交回新的出牌座標。"""

    def wait(self, timeout=None):
        """只讀取取消結果；提示未消失或狀態不符時禁止重送。"""
        started = self.clock()
        guard = getattr(self.base_verifier, "region_guard", None)
        polls = 0

        def finish(error=None):
            """沿用共用執行器的回執。"""
            return VerifyResult(error is None, error is None, (self.clock() - started) * 1000,
                                polls, 0.0, error)

        for _ in range(2):
            self.sleep(self.poll_interval)
            if not self.controller.is_running:
                return finish(ERR_CONTROLLER_NOT_RUNNING)
            if self.foreground_check and not self.foreground_check():
                return finish(ERR_WINDOW_NOT_FOREGROUND)
            if guard and not guard():
                return finish(ERR_FRAME_SIZE_CHANGED)
            frame = self.controller.capture()
            polls += 1
            if frame is None:
                return finish(ERR_CAPTURE_FAILED)
            if self.frame_size and (frame.shape[1], frame.shape[0]) != self.frame_size:
                return finish(ERR_FRAME_SIZE_CHANGED)
            # 取消不是副露，不可沿用前一幀的按鈕或牌框。
            data = self.vision.detect(frame)
            boxes = boxes_from_cards(data.get("hand_cards", ()), self.vision.last_back)
            if (not data.get("is_my_turn") or data.get("is_animating") or data.get("in_settlement")
                    or data.get("action_buttons") or needs_recapture(data)
                    or not all(b.confidence >= self.min_confidence for b in boxes)
                    or Counter(b.tile for b in boxes) != Counter(self.expected)):
                return finish(ERR_STATE_MISMATCH)
        self.boxes = boxes
        return finish()


class KongVerifier(MeldVerifier):
    """每次都重讀副露和手牌，兩幀補牌相同才提交，禁止僅憑像素變化通過。"""

    replacement_tile = None

    def wait(self, timeout=None):
        """在限定次數內等待穩定結果，逾時交回呼叫端暫停。"""
        started = self.clock()
        previous = None
        polls = 0

        def finish(error=None):
            """沿用操作回執的驗證格式。"""
            return VerifyResult(error is None, error is None, (self.clock() - started) * 1000,
                                polls, 0.0, error)

        region_guard = getattr(self.base_verifier, "region_guard", None)
        for _ in range(self.attempts):
            self.sleep(self.poll_interval)
            if not self.controller.is_running:
                return finish(ERR_CONTROLLER_NOT_RUNNING)
            if self.foreground_check and not self.foreground_check():
                return finish(ERR_WINDOW_NOT_FOREGROUND)
            if region_guard and not region_guard():
                return finish(ERR_FRAME_SIZE_CHANGED)
            frame = self.controller.capture()
            polls += 1
            if frame is None:
                return finish(ERR_CAPTURE_FAILED)
            if self.frame_size and (frame.shape[1], frame.shape[0]) != self.frame_size:
                return finish(ERR_FRAME_SIZE_CHANGED)
            data = self.vision.detect(frame, scan_melds=True)
            tile = self.expected.replacement(data, self.vision.last_back, self.min_confidence)
            if tile is not None and tile == previous:
                self.replacement_tile = tile
                return finish()
            previous = tile
        return finish(ERR_ACTION_TIMEOUT)
