"""桌面出牌核對：正常路徑消費主迴圈觀察；保留逾時及未穩定的唯讀補驗證。"""
from collections import Counter
from statistics import median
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


def draw_delta(before, after, boxes, tile):
    """只接受唯一少指定牌、最右多另一張的等長牌列。"""
    return (len(before) == len(after) >= 2 and boxes[-1].x > boxes[-2].x
            and Counter(before) - Counter(after) == Counter([tile])
            and Counter(after) - Counter(before) == Counter([after[-1]]))


def trusted_turn(data):
    """摸牌推定須是有效的自己回合，無按鈕、動畫或結算。"""
    validity = data.get("validity") or {}
    return (data.get("is_my_turn") is True and not data.get("action_buttons")
            and data.get("is_animating") is False and not _is_round_over(data)
            and validity.get("is_valid") is True and not validity.get("need_recap"))


class PendingDiscard:
    """只消費已辨識的快照。沒有擷取、模板辨識、滑鼠或等待迴圈。"""

    def __init__(self, check, melds):
        self.check = check
        check.deferred = True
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

    def occurrence(self, tile, boxes):
        """重拍確認後，只有同列且明顯分隔的最右重複牌才優先點選。"""
        check = self.check
        if (not check.confirmed_row or len(boxes) < 3 or check.before.count(tile) < 2
                or boxes[-1].tile != tile or tuple(b.tile for b in boxes) != check.before
                or discard_hand_rows(boxes, check.shape) is None):
            return 0
        width = median(b.w for b in boxes)
        if any(b.confidence < check.minimum or abs(b.y - boxes[-1].y) > width * .15
               or abs(b.w - width) > width * .2 or abs(b.h - boxes[-1].h) > width * .2
               for b in boxes):
            return 0
        gaps = [r.x - l.x - l.w for l, r in zip(boxes, boxes[1:])]
        # 依牌寬縮放，排除一般框位抖動及錯列的大空隙。
        if (min(gaps) >= -.15 * width and .18 * width <= gaps[-1] <= .8 * width
                and gaps[-1] >= max(gaps[:-1]) + .05 * width):
            check.report("discard_draw_slot", tile=tile, gap=gaps[-1], width=width)
            return -1
        return 0

    def start(self, tile, phase):
        """ROI 通過或逾時看到摸牌候選後，等待主迴圈獨立核對。"""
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
        if self.check.draw_candidate is not None and not done:
            # 逾時後只補一次獨立觀察，避免等待到另一輪才誤認。
            done, error = True, ERR_DISCARD_UNCONFIRMED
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
        if self.check.draw_candidate is not None and (
                after != self.check.draw_candidate or not trusted_turn(data)
                or snap.phase != PHASE_MY_TURN or status != HAND_MY_TURN):
            return True, ERR_DISCARD_UNCONFIRMED, "conflicting_draw"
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
            if draw_delta(before, after, boxes, self.tile):
                self.removed, self.drawn = self.tile, after[-1]
                self.resolution = "inferred_next_draw"
                return True, None, self.resolution
            if Counter(before) != Counter(after):
                return True, ERR_DISCARD_UNCONFIRMED, "ambiguous_draw"
        return False, None, "no_transition"


class DiscardCheck:
    """每次出牌建立一份；只讀取點擊後新幀，永不操作滑鼠。"""

    def __init__(self, before, controller, vision, region, *, foreground, region_guard,
                 min_confidence, delay, sleep, clock, report, observer=None, confirmed_row=False, save_poll=None):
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
        self.confirmed_row = confirmed_row
        self.save_poll = save_poll
        self.deferred = False
        self.draw_candidate = None
        self.last_capture = None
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
        if self.draw_candidate is not None and error == ERR_ACTION_TIMEOUT:
            return error  # 最終結果由主迴圈統一發布。
        self.report("vision_discard_unconfirmed" if error else "vision_discard_confirmed",
                    tile=tile, source=source, removed=self.removed, frames=self.reads,
                    unstable=source == "discard_state", hand_count_before=len(self.before),
                    reason=error or self.reason, detail=self.reason, hand_row_reused=self.reused,
                    confirmation_ms=round((self.clock() - started) * 1000, 1))
        return error

    def _observe(self, tile, source):
        """可信單幀可確認正確牌；錯牌或未穩定的 ROI 需要第二幀。"""
        previous = None
        waiting = next_draw = None
        controls = getattr(self.vision.detector, "detect_controls", None)
        while self.reads < 3:
            if self.reads or source == "discard_state":
                # 慢辨識已跨過重拍間隔，不再額外等待。
                elapsed = 0 if self.last_capture is None else self.clock() - self.last_capture
                if elapsed < self.delay:
                    self.sleep(self.delay - elapsed)
            if error := self.guard():
                return error
            self.last_capture = self.clock()
            frame = self.controller.capture()
            captured = self.clock()
            self.removed = None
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
                try:
                    boxes = self.vision.hand_boxes(frame)
                    state = self.vision.last_state
                except Exception as exc:
                    if not self.guard() and source in ("timeout", "game_state", "discard_state"):
                        self._report_poll(frame, source, tile, captured, {}, (), (),
                                          False, False, False, str(exc))
                    raise
            if error := self.guard():
                return error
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
            draw_read = (
                self.deferred and source in ("timeout", "game_state") and not paired
                and self.suspect is None and trusted_turn(state) and rows is not None
                and len(boxes) == len(state.get("hand_cards", ()))
                and all(0 <= b.tile < 34 and b.confidence >= self.minimum for b in boxes)
                and len(after) == len(self.before)
            )
            candidate = draw_read and draw_delta(self.before, after, boxes, tile)
            if source in ("timeout", "game_state", "discard_state"):
                self._report_poll(frame, source, tile, captured, state, after, boxes,
                                  stable, paired, candidate)
                if error := self.guard():
                    return error
            if _is_round_over(state):
                self.reason = "settlement"
                return ERR_DISCARD_UNCONFIRMED
            # 不穩定時仍用原有三幀。先看到指定牌離手，再看到兩次相同摸牌，末幀須穩定。
            if source == "discard_state" and self.deferred:
                clean = (not state.get("active_animations") and not state.get("action_buttons")
                         and state.get("in_settlement") is False and state.get("is_animating") is False
                         and validity.get("is_valid") is True and not validity.get("need_recap")
                         and not paired and rows is not None and len(boxes) == len(state.get("hand_cards", ()))
                         and all(0 <= b.tile < 34 and b.confidence >= self.minimum for b in boxes))
                if self.reads == 1 and clean and self.removed == tile:
                    waiting = after
                elif (waiting and clean and trusted_turn(state) and after[:-1] == waiting
                      and draw_delta(self.before, after, boxes, tile)):
                    if self.reads == 2:
                        next_draw = after
                    elif self.reads == 3 and stable and after == next_draw:
                        self.removed = tile
                        self.reason = "discard_then_draw"
                        return None
            if draw_read and stable and not candidate and Counter(after) != Counter(self.before):
                self.reason = "ambiguous_draw"
                return ERR_DISCARD_UNCONFIRMED
            if candidate:
                # 此幀只提供候選，下一幀仍須完整、穩定且相同，不能直接寫成功。
                self.draw_candidate = after
                return ERR_ACTION_TIMEOUT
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

    def _report_poll(self, frame, source, tile, captured, state, after, boxes, stable, paired, candidate, detection_error=None):
        """記錄補驗證已擷取的幀，存圖失敗不改變牌差結果。"""
        detected = self.clock()
        path = failure = None
        if self.save_poll:
            try:
                path = self.save_poll(frame, self.reads)
            except Exception as exc:
                failure = str(exc)
        self.report("vision_discard_poll", source=source, tile=tile, frame=self.reads,
                    hand=list(after), missing=list((Counter(self.before) - Counter(after)).elements()),
                    added=list((Counter(after) - Counter(self.before)).elements()),
                    low=[i for i, b in enumerate(boxes) if b.confidence < self.minimum],
                    stable=stable, paired=paired, valid=(state.get("validity") or {}).get("is_valid"),
                    turn=state.get("is_my_turn"), buttons=bool(state.get("action_buttons")),
                    animating=state.get("is_animating"), settlement=_is_round_over(state),
                    draw_candidate=candidate, removed=self.removed, image=path, image_error=failure,
                    detection_error=detection_error,
                    capture_ms=round((captured - self.last_capture) * 1000, 2),
                    detect_ms=round((detected - captured) * 1000, 2))
