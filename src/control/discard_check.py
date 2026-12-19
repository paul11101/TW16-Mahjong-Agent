"""桌面出牌核對：正常路徑消費主迴圈觀察；保留逾時及未穩定的唯讀補驗證。"""
from collections import Counter
import time

import numpy as np

from src.control.errors import (
    ERR_ACTION_TIMEOUT,
    ERR_CAPTURE_FAILED, ERR_CONTROLLER_NOT_RUNNING, ERR_DISCARD_MISMATCH,
    ERR_DISCARD_UNCONFIRMED, ERR_FRAME_SIZE_CHANGED, ERR_WINDOW_NOT_FOREGROUND,
)
from src.control.vision_adapter import (
    _discard_turn_has_ended, _is_round_over, boxes_from_cards, discard_hand_rows, normalize_frame,
)
from src.control.game_profile import HAND_MY_TURN, HAND_WAITING
from src.control.game_runner import PHASE_MY_TURN, PHASE_OVER


def removed_tile(before, after):
    """暗牌必須恰少一張，不能同時多牌、換牌或忽略重複牌。"""
    if len(before) != len(after) + 1:
        return None
    missing = Counter(before) - Counter(after)
    if sum(missing.values()) == 1:
        return next(iter(missing))
    return None


class PendingDiscard:
    """只消費已辨識的快照。沒有擷取、模板辨識、滑鼠或等待迴圈。"""

    def __init__(self, check, melds):
        self.check = check
        self.melds = melds
        self.meld_count = len(melds)
        self.source = None
        self.suspect = None
        self.resolution = "unconfirmed"
        self.removed = self.drawn = None
        self.trace = None
        self.publish = None
        self.frames = 0
        self.compare_ms = 0.
        self.observe_ms = 0.

    def start(self, tile, phase):
        """只在真正的棄牌 ROI 成功後進入待核對狀態。"""
        self.tile, self.source = tile, phase
        self.started = time.perf_counter()

    def evaluate(self, snap):
        """回傳 (是否定案, 錯誤碼)；同張摸回或缺少中間證據不得解鎖。"""
        self.frames += 1
        started = time.perf_counter()
        try:
            done, error, reason = self._compare(snap)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            done, error, reason = True, ERR_DISCARD_UNCONFIRMED, f"invalid_snapshot: {exc}"
        self.compare_ms += (time.perf_counter() - started) * 1000
        self.check.report("discard_observation", tile=self.tile, frame=self.frames, reason=reason,
                          removed=self.removed, drawn=self.drawn, source=self.source)
        return done, error

    def _compare(self, snap):
        """直接牌差需已交出回合；同張數須唯一少指定牌並在最右多出另一張。"""
        self.removed = self.drawn = None
        if snap is None:
            return False, None, "missing_or_unstable"
        data = snap.data or {}
        if snap.phase == PHASE_OVER or _is_round_over(data):
            return True, ERR_DISCARD_UNCONFIRMED, "settlement"
        if len(self.melds) != self.meld_count:
            return True, ERR_DISCARD_UNCONFIRMED, "meld_changed"
        if snap.detail.get("transient") or snap.detail.get("meld_hand_reused"):
            return False, None, "transition_or_cached"
        valid = data.get("validity") or {}
        if (data.get("is_animating") is not False or valid.get("is_valid") is not True
                or valid.get("need_recap") or (data.get("verification") or {}).get("is_stable") is not True):
            return False, None, "not_trusted"
        cards = data.get("hand_cards", ())
        boxes = boxes_from_cards(cards, self.check.vision.last_back)
        if (len(boxes) != len(cards) or discard_hand_rows(boxes, self.check.shape) is None
                or not all(b.tile < 34 and b.confidence >= self.check.minimum for b in boxes)):
            return False, None, "unreliable_boxes"
        before = self.check.before
        after = tuple(b.tile for b in boxes)
        status = snap.detail.get("hand_status")
        if status == HAND_WAITING and _discard_turn_has_ended(data):
            self.removed = removed_tile(before, after)
            if self.removed is None:
                return True, ERR_DISCARD_UNCONFIRMED, "unexpected_delta"
            if self.suspect is not None:
                if self.suspect == self.removed:
                    return True, ERR_DISCARD_MISMATCH, "repeated_wrong_tile"
                return True, ERR_DISCARD_UNCONFIRMED, "conflicting_hands"
            if self.removed != self.tile:
                self.suspect = self.removed
                return False, None, "suspected_mismatch"
            self.resolution = "direct"
            return True, None, self.resolution
        if (snap.phase == PHASE_MY_TURN and status == HAND_MY_TURN and data.get("is_my_turn") is True
                and len(after) == len(before) and not data.get("action_buttons")):
            if self.suspect is not None:
                return True, ERR_DISCARD_UNCONFIRMED, "conflicting_hands"
            removed = list((Counter(before) - Counter(after)).elements())
            added = list((Counter(after) - Counter(before)).elements())
            if removed == [self.tile] and added == [after[-1]] and boxes[-1].x > boxes[-2].x:
                self.removed, self.drawn = self.tile, after[-1]
                self.resolution = "inferred_next_draw"
                return True, None, self.resolution
            if removed or added:
                return True, ERR_DISCARD_UNCONFIRMED, "ambiguous_draw"
        return False, None, "no_transition"


class DiscardCheck:
    """每次出牌建立一份；只讀取點擊後新幀，永不操作滑鼠。"""

    def __init__(self, before, controller, vision, region, *, foreground, region_guard,
                 min_confidence, delay, sleep, clock, report, observer=None):
        self.before = tuple(before)
        self.controller = controller
        self.vision = vision
        self.shape = (region.height, region.width)
        self.foreground = foreground
        self.region_guard = region_guard
        self.minimum = max(.6, min_confidence)
        self.delay = delay
        self.sleep = sleep
        self.clock = clock
        self.report = report
        self.observer = observer
        self.generation = controller.pause_count
        self.reads = 0
        self.suspect = None

    def guard(self):
        """重查觀察代次、焦點與區域；快速暫停恢復也會失效。"""
        if not self.controller.observation_current or self.controller.pause_count != self.generation:
            return ERR_CONTROLLER_NOT_RUNNING
        if self.foreground and not self.foreground():
            return ERR_WINDOW_NOT_FOREGROUND
        if self.region_guard and not self.region_guard():
            return ERR_FRAME_SIZE_CHANGED
        return None

    def __call__(self, tile, source):
        """回傳 None 代表指定牌已確認，其他值是停止原因。"""
        started = self.clock()
        self.removed = None
        self.reason = "insufficient_evidence"
        self.reused = False
        try:
            error = self._observe(tile, source)
        except Exception as exc:
            # 點擊已送出，不得讓辨識例外跳過失敗回執或被當成可重點。
            self.reason = f"{type(exc).__name__}: {exc}"
            error = ERR_DISCARD_UNCONFIRMED
        self.report("vision_discard_unconfirmed" if error else "vision_discard_confirmed",
                    tile=tile, source=source, removed=self.removed, frames=self.reads,
                    unstable=source == "discard_state", hand_count_before=len(self.before),
                    reason=error or self.reason, detail=self.reason, hand_row_reused=self.reused,
                    confirmation_ms=round((self.clock() - started) * 1000, 1))
        return error

    def _observe(self, tile, source):
        """可信單幀可確認正確牌；錯牌或未穩定的 ROI 需要第二幀。"""
        previous = None
        controls = getattr(self.vision.detector, "detect_controls", None)
        while self.reads < 3:
            if self.reads or source == "discard_state":
                self.sleep(self.delay)
            if error := self.guard():
                return error
            frame = self.controller.capture()
            self.reads += 1
            if error := self.guard():
                return error
            if frame is None:
                return ERR_CAPTURE_FAILED
            if frame.shape[:2] != self.shape:
                return ERR_FRAME_SIZE_CHANGED

            # 只有完整牌列逐像素相同才省略模板比對；回合燈仍需重新讀取。
            paired = False
            if previous is not None and controls:
                old, rows, old_boxes = previous
                if np.array_equal(old, frame[rows]):
                    image, _ = normalize_frame(frame, self.vision.base_height)
                    state = controls(image)
                    boxes = old_boxes
                    paired = True
                    self.reused = True
            if not paired:
                boxes = self.vision.hand_boxes(frame)
                state = self.vision.last_state
            if error := self.guard():
                return error
            if _is_round_over(state):
                self.reason = "settlement"
                return ERR_DISCARD_UNCONFIRMED

            validity = state.get("validity") or {}
            rows = discard_hand_rows(boxes, frame.shape)
            trusted = (
                _discard_turn_has_ended(state) and rows is not None
                and not validity.get("need_recap") and validity.get("is_valid") is not False
                and (paired or (validity.get("is_valid") is True
                                and len(boxes) == len(state.get("hand_cards", ()))))
                and all(b.confidence >= self.minimum for b in boxes)
            )
            after = tuple(b.tile for b in boxes)
            self.removed = removed_tile(self.before, after) if trusted else None
            stable = (state.get("verification") or {}).get("is_stable") is True
            if self.removed is not None:
                if self.suspect is not None and self.suspect != self.removed:
                    self.reason = "conflicting_hands"
                    return ERR_DISCARD_UNCONFIRMED
                if self.removed != tile:
                    if self.suspect == self.removed and (paired or stable):
                        self.reason = "wrong_tile"
                        return ERR_DISCARD_MISMATCH
                    self.suspect = self.removed
                elif paired or (stable and source != "discard_state"):
                    self.reason = "expected_delta"
                    if self.observer and not state.get("action_buttons"):
                        self.observer.remember_waiting(after, self.guard)
                    return None
                previous = (frame[rows].copy(), rows, boxes)
            else:
                previous = None
            # 初次逾時先保留原本的 grace 機會；有錯牌跡象則必須先查清。
            if (source == "timeout" and self.reads < 3 and self.suspect is None
                    and not (previous and controls)):
                return ERR_ACTION_TIMEOUT
        return ERR_DISCARD_UNCONFIRMED
