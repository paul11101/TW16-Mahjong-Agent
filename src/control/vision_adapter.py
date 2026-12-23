"""視覺接入（W8）：把 perception/detector.py 的輸出轉成整合端用的格式。

本模組沿用 MahjongDetector.detect_full_state() 的手牌與按鈕辨識，再補接桌面版棄牌提示：

1. normalize_frame()：detector 的模板是 3543x1981 畫面裁切的，且只做「同比例縮小加速」，
   沒有針對解析度調整模板大小。所以整合端先把畫面縮放到 detector.base_height 高再丟進去，
   回傳的 bbox 再乘回比例，換回「真實 frame 座標」（TileBox 一律是 frame 座標）。
2. DetectorVision.checked_hand_boxes(frame)：出牌前重拍時，只交回可採用的牌框。
3. VisionObserver.snapshot()：給 GameRunner 用的觀察器，階段由畫面推出
   （結算 -> over、動畫中 -> waiting、有輪到自己指示且手牌張數正確 -> my_turn、有按鈕 -> reaction）。
   啟用 scan_reaction_target 時，沿用一般牌模板辨識吃、碰、槓畫面的棄牌及來源。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import time
from typing import Any, Callable, Sequence

import numpy as np

from src.control.button_mapper import ButtonBox
from src.control.game_profile import HAND_MY_TURN, HAND_WAITING, ITAIWANMJ16, classify_hand
from src.control.game_runner import (
    PHASE_MY_TURN,
    PHASE_OVER,
    PHASE_REACTION,
    PHASE_WAITING,
    Snapshot,
)
from src.control.tile_mapper import TileBox

DEFAULT_BASE_HEIGHT = 1980.0
MIN_MELD_BUTTON_CONFIDENCE = 0.70

# 按鈕模板名稱 -> 動作；依序比對（小寫、去掉 btn_ 前綴後做「包含」比對）。
# 模板實際檔名由視覺決定，請對照 data/samples 內的 btn_*.png 確認。
BUTTON_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("chi", "chi"), ("吃", "chi"),
    ("pong", "pong"), ("peng", "pong"), ("碰", "pong"),
    ("kong", "kong"), ("gang", "kong"), ("槓", "kong"),
    ("win", "win"), ("胡", "win"), ("hu", "win"),
    ("pass", "pass"), ("guo", "pass"), ("過", "pass"),
    ("cancel", "pass"), ("quxiao", "pass"), ("取消", "pass"),
)


def button_action(name: str) -> str | None:
    """模板名稱 -> chi/pong/kong/win/pass；認不得回傳 None。"""
    text = str(name).lower()
    if text.startswith("btn_"):
        text = text[4:]
    for keyword, action in BUTTON_KEYWORDS:
        if keyword in text:
            return action
    return None


def normalize_frame(frame: np.ndarray, base_height: float = DEFAULT_BASE_HEIGHT) -> tuple[np.ndarray, float]:
    """把畫面縮放到 base_height 高。回傳 (縮放後畫面, 回推係數)；bbox * 係數 = 真實 frame 座標。"""
    image = np.ascontiguousarray(frame)
    height, width = image.shape[:2]
    target = int(round(base_height))
    if abs(height - target) <= 1:
        return image, 1.0

    import cv2

    factor = target / height
    interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (int(round(width * factor)), target), interpolation=interpolation)
    return resized, height / target


def _scaled_bbox(bbox: Sequence[float], back: float) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return round(x * back), round(y * back), round(w * back), round(h * back)


def boxes_from_cards(
    cards: Sequence[dict[str, Any]],
    back: float = 1.0,
    *,
    zone: str = "hand",
    margin_as_low: bool = True,
    low_conf_value: float = 0.5,
) -> list[TileBox]:
    """detector 的牌清單 -> TileBox（由左到右）。

    name 不是 0~41 的整數就略過。margin_as_low：detector 標記 low_confidence（第一名與第二名太接近）
    的牌，信心壓到 low_conf_value，refresh_hand 會把它當低信心重拍，不會盲點。
    """
    boxes: list[TileBox] = []
    for card in cards:
        try:
            tile = int(card["name"])
            x, y, w, h = _scaled_bbox(card["bbox"], back)
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= tile <= 41:
            continue

        confidence = float(card.get("confidence", 0.0))
        if margin_as_low and card.get("low_confidence"):
            confidence = min(confidence, low_conf_value)
        boxes.append(TileBox(tile, x, y, w, h, confidence=confidence, zone=zone))

    return sorted(boxes, key=lambda b: (b.x, b.y))


def needs_recapture(state: dict[str, Any]) -> bool:
    """讀取辨識結果的重拍、有效性與多幀穩定訊號。"""
    validity = state.get("validity") or {}
    verification = state.get("verification") or {}
    return (
        bool(validity.get("need_recap"))
        or validity.get("is_valid") is False
        or verification.get("is_stable") is False
    )


def _is_round_over(state: dict[str, Any]) -> bool:
    """流局橫幅本身即代表終局，無須再等結算按鈕。"""
    return bool(state.get("in_settlement") or "anim_round_draw" in (state.get("active_animations") or ()))


def _discard_turn_has_ended(state: dict[str, Any]) -> bool:
    """只接受已離開自己回合，且未進入動畫或結算的畫面。"""
    return state.get("is_my_turn") is False and not state.get("is_animating") and not _is_round_over(state)


def boxes_from_buttons(buttons: Sequence[dict[str, Any]], back: float = 1.0) -> list[ButtonBox]:
    """愛台灣只在可操作時顯示吃、碰、槓；若有 enabled 欄位則以明確狀態為準。"""
    out: list[ButtonBox] = []
    for item in buttons:
        action = button_action(item.get("name", ""))
        if action is None:
            continue
        try:
            x, y, w, h = _scaled_bbox(item["bbox"], back)
        except (KeyError, TypeError, ValueError):
            continue
        enabled = item.get("enabled", True) is True
        out.append(ButtonBox(action, x, y, w, h, enabled=enabled))
    return out


def _action_area_bands(height: int, width: int) -> tuple[tuple[str, slice, slice], ...]:
    """比對範圍是下半部與上半部中央，分段以便在日誌定位變化。"""
    middle = height // 2
    hand_band = int(height * 0.68)
    bottom_strip = int(height * 0.94)
    full_width = slice(0, width)
    # 上半部只比對會出現動畫的中央區，避開右上角倒數。
    return (
        ("lower_table", slice(middle, hand_band), full_width),
        ("hand_band", slice(hand_band, bottom_strip), full_width),
        ("bottom_strip", slice(bottom_strip, height), full_width),
        ("upper_center", slice(int(height * 0.30), middle), slice(width // 4, width * 3 // 4)),
    )


def same_action_areas(previous: np.ndarray, fresh: np.ndarray) -> bool:
    """逐像素確認手牌、回合提示、操作按鈕和中央牌桌未變。"""
    return previous.shape == fresh.shape and all(
        np.array_equal(previous[rows, cols], fresh[rows, cols])
        for _, rows, cols in _action_area_bands(*fresh.shape[:2])
    )


def changed_action_areas(previous: np.ndarray, fresh: np.ndarray) -> list[dict[str, Any]]:
    """列出同尺寸 BGR 畫面比對中的變動像素數及畫面座標 (x, y, w, h)。"""
    changes = []
    for area, rows, cols in _action_area_bands(*fresh.shape[:2]):
        before = previous[rows, cols]
        after = fresh[rows, cols]
        if np.array_equal(before, after):
            continue
        pixels = np.any(before != after, axis=2)
        ys = np.flatnonzero(pixels.any(axis=1))
        xs = np.flatnonzero(pixels.any(axis=0))
        changes.append({
            "area": area,
            "changed_pixels": int(np.count_nonzero(pixels)),
            "bbox": [cols.start + int(xs[0]), rows.start + int(ys[0]),
                     int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)],
        })
    return changes


def discard_hand_rows(boxes: Sequence[TileBox], frame_shape: Sequence[int]) -> slice | None:
    """用可信牌框圈定手牌高度，橫向保留整列以檢查新出現或移動的牌。"""
    height, width = frame_shape[:2]
    if not boxes or any(
        not (0 <= box.x < box.x + box.w <= width and 0 <= box.y < box.y + box.h <= height)
        for box in boxes
    ):
        return None
    padding = max(box.h for box in boxes) // 8
    top = min(box.y for box in boxes) - padding
    bottom = max(box.y + box.h for box in boxes) + padding
    return slice(max(0, top), min(height, bottom))


@dataclass(frozen=True)
class ConfirmedMeldFrame:
    """副露後已辨識的暗牌和對應的原始截圖。"""

    frame: np.ndarray
    state: dict[str, Any]
    back: float
    min_confidence: float
    proof_guard: Callable[[], bool] | None = None

    def matches(self, frame: np.ndarray) -> bool:
        """確認手牌區、回合提示、操作按鈕和中央牌桌沒有變化。"""
        return same_action_areas(self.frame, frame)

    def can_reuse_hand(self, state: dict[str, Any], back: float) -> bool:
        """新畫面仍可出牌且暗牌相符時，可用這次辨識的牌框。"""
        if needs_recapture(state):
            return False
        if not state.get("is_my_turn") or state.get("is_animating") or state.get("in_settlement"):
            return False
        boxes = boxes_from_cards(state.get("hand_cards", ()), back)
        confirmed = boxes_from_cards(self.state.get("hand_cards", ()), self.back)
        return (
            all(box.confidence >= self.min_confidence for box in boxes)
            and Counter(box.tile for box in boxes) == Counter(box.tile for box in confirmed)
        )


def _same_controls(previous, image, base_height):
    """完整比對 MahjongDetector 控制區輸入，含動畫、按鈕、回合箭頭及結算。"""
    old, _ = normalize_frame(previous, base_height)
    h, w = image.shape[:2]
    # 在正規化後比對，避免縮放插值從邊界帶入不同像素。箭頭包含在按鈕範圍內。
    return (old.shape == image.shape and all(
        np.array_equal(old[rows, cols], image[rows, cols])
        for rows, cols in (
            (slice(int(h * .30), int(h * .70) + 1), slice(int(w * .25), int(w * .75) + 1)),
            (slice(int(h * .45), int(h * .90) + 1), slice(int(w * .40), int(w * .95) + 1)),
            (slice(int(h * .85), None), slice(None)),
        )
    ))


def _arrow_diagnostics(detector, old, image, changed, info):
    """分開看箭頭框內外的變化，僅作診斷，絕不遮掉辨識輸入。"""
    if "arrow" not in changed or old.shape != image.shape:
        return
    import cv2
    arrow = detector.control_roi(image, "arrow")
    ax, ay = arrow["left"], arrow["top"]
    bx, by = ax + arrow["width"], ay + arrow["height"]
    info["arrow_only"] = False
    for name in changed:
        if name == "arrow":
            continue
        r = detector.control_roi(image, name)
        x, y = r["left"], r["top"]
        right, bottom = x + r["width"], y + r["height"]
        # 只讀各區扣除箭頭矩形後的四條帶，避免建立整張差異圖。
        for x0, y0, x1, y1 in (
            (x, y, right, min(ay, bottom)), (x, max(by, y), right, bottom),
            (x, max(y, ay), min(ax, right), min(by, bottom)),
            (max(bx, x), max(y, ay), right, min(by, bottom)),
        ):
            if x0 < x1 and y0 < y1 and cv2.norm(
                    old[y0:y1, x0:x1], image[y0:y1, x0:x1], cv2.NORM_INF):
                return
    info["arrow_only"] = True
    check = getattr(detector, "_has_turn_arrow", None)
    if callable(check):
        info["blue_arrow"] = any(check(frame[ay:by, ax:bx]) for frame in (old, image))


def _changed_controls(detector, previous, image, base_height, info=None):
    """在正規化後逐區逐像素比對，不能忽略單像素變化。"""
    old, _ = normalize_frame(previous, base_height)
    changed = []
    for kind in ("animation", "buttons", "arrow", "settlement"):
        roi = detector.control_roi(image, kind)
        x, y = roi["left"], roi["top"]
        area = (slice(y, y + roi["height"]), slice(x, x + roi["width"]))
        if old.shape != image.shape or not np.array_equal(old[area], image[area]):
            changed.append(kind)
    if info is not None:
        _arrow_diagnostics(detector, old, image, changed, info)
    return changed


def _frame_check(state, path, started):
    """保留實際辨識結果，區分未穩定、無效手牌和重拍要求。"""
    valid = state.get("validity") or {}
    stable = (state.get("verification") or {}).get("is_stable")
    reason = ("empty" if not state else "invalid" if valid.get("is_valid") is False
              else "recap" if valid.get("need_recap") else "unstable" if stable is False
              else "animation" if state.get("is_animating") else "observed")
    return dict(path=path, reason=reason, stable=stable, validity=valid.get("reasons", []),
                count=len(state.get("hand_cards") or ()), ms=round((time.perf_counter()-started)*1000, 2))


class DetectorVision:
    """包住 MahjongDetector：每次呼叫都先正規化畫面，再把結果換回真實座標。"""

    def __init__(
        self,
        detector: Any,
        *,
        base_height: float | None = None,
        scan_buttons: bool = False,
        scan_reaction_target: bool = False,
        scan_record_targets: bool = False,
        margin_as_low: bool = True,
    ) -> None:
        self.detector = detector
        self.base_height = float(base_height or getattr(detector, "base_height", DEFAULT_BASE_HEIGHT))
        self.scan_buttons = scan_buttons  # True 會一併掃河牌／副露／按鈕（detector 目前綁在一起，較慢）
        self.scan_reaction_target = scan_reaction_target
        # 收集模式也要替只有胡、過的反應找出牌者，辨識不到就留空。
        self.target_actions = ("chi", "pong", "kong", "win", "pass") if scan_record_targets else ("chi", "pong", "kong")
        self.margin_as_low = margin_as_low
        self.last_state: dict[str, Any] = {}
        self.last_back: float = 1.0
        self._reaction_templates: list[tuple[int, np.ndarray]] | None = None
        self._confirmed_meld_frame: ConfirmedMeldFrame | None = None
        self.draw_check = None  # 僅真人桌啟用；流局後直接換局，不能等待結算按鈕。
        self.hand_reuse = False
        self.reuse_discard_controls = False  # 只供已知控制區配置的真人桌入口使用
        self.discard_window = None
        self.discard_only = False  # 由真人桌確認未要求花牌資料時啟用。
        self.pass_read_reason = None
        self.hand_shadow = None  # 由正式入口選擇性啟用；不改變辨識流程
        self.shadow_buffer = None  # 只有待核對的單次觀察期間才保存輸入

    def detect(self, frame: np.ndarray, *, scan_melds: bool = False) -> dict[str, Any]:
        """平時只讀操作區，槓後才額外辨識副露區。"""
        image, back = normalize_frame(frame, self.base_height)
        state = self.detector.detect_full_state(image, scan_secondary_rois=self.scan_buttons or scan_melds) or {}
        return self._finish_detection(frame, image, back, state, scan_melds)

    def refresh_meld(self, original, frame, state, min_confidence):
        """僅沿用同一觀察中逐像素未變的可信暗牌，重查按鈕、槓及出牌者。"""
        controls = getattr(self.detector, "detect_controls", None)
        if (not callable(controls) or not self.scan_reaction_target or self.scan_buttons
                or original is None or original.shape != frame.shape or state is not self.last_state
                or needs_recapture(state) or _is_round_over(state) or state.get("is_animating")
                or state.get("is_my_turn") is not False or not state.get("reaction_target")
                or (state.get("validity") or {}).get("is_valid") is not True
                or (state.get("verification") or {}).get("is_stable") is not True):
            return None
        cards = state.get("hand_cards", ())
        boxes = boxes_from_cards(cards, self.last_back)
        rows = discard_hand_rows(boxes, frame.shape)
        if (rows is None or len(boxes) != len(cards)
                or not all(b.confidence >= max(.6, min_confidence) for b in boxes)
                or not np.array_equal(original[rows], frame[rows])):
            return None
        image, back = normalize_frame(frame, self.base_height)
        if back != self.last_back:
            return None
        fresh = controls(image)
        # 局部重拍不寫入手牌歷史，也不沿用舊的反應目標或按鈕。
        return self._finish_detection(frame, image, back, {**fresh, "hand_cards": cards}, False)

    def _finish_detection(self, frame, image, back, state, scan_melds):
        """完整辨識和快速重拍共用原尺寸槓補查及目標比對。"""
        # 部分尺寸正規化後會漏槓。原圖只補候選，仍須通過唯一性、穩定及重拍檢查。
        if self.scan_reaction_target and back != 1.0 and not scan_melds:
            buttons = state.get("action_buttons", ())
            kinds = {button_action(b.get("name", "")) for b in buttons}
            native = getattr(self.detector, "detect_controls", None)
            if native and "kong" not in kinds and (state.get("is_my_turn") or kinds.intersection({"pong", "pass"})):
                # 原尺寸僅消費按鈕，回合、結算和動畫仍取同一幀的完整正規化結果。
                buttons_only = getattr(self.detector, "detect_native_buttons", None)
                native_buttons = (buttons_only(frame) if callable(buttons_only)
                                  else native(frame).get("action_buttons", ()))
                extra = [
                    {**b, "bbox": _scaled_bbox(b["bbox"], 1 / back)}
                    for b in native_buttons
                    if button_action(b.get("name", "")) == "kong" and "bbox" in b
                ]
                if extra:
                    state = {**state, "action_buttons": [*buttons, *extra]}
        if (
            self.scan_reaction_target
            and not any(state.get(flag) for flag in ("is_my_turn", "is_animating", "in_settlement"))
            and any(
                button_action(b.get("name", "")) in self.target_actions
                and b.get("confidence", 0.0) >= MIN_MELD_BUTTON_CONFIDENCE
                for b in state.get("action_buttons", ())
            )
        ):
            state = {**state, "reaction_target": self._match_reaction_target(image)}
        self.last_state, self.last_back = state, back
        return state

    def _waiting_controls(self, image, previous, info):
        """僅限上一幀已確認沒有提示的等待畫面。任何新提示都交回完整辨識。"""
        detector = self.detector
        if not all(callable(getattr(detector, name, None)) for name in (
            "control_roi", "prepare_controls", "detect_control_animation",
            "detect_control_buttons", "detect_turn_and_settlement",
        )):
            # 相容只有 detect_controls 的辨識器，沿用原本的整組比對。
            if not _same_controls(previous.frame, image, self.base_height):
                info["controls"] = "legacy_refresh"
                return detector.detect_controls(image)
            changed = []
        else:
            changed = _changed_controls(detector, previous.frame, image, self.base_height, info)
        info["changed_regions"] = changed
        info["controls"] = "full_hit" if not changed else "refresh"
        fresh = {key: previous.state[key] for key in (
            "is_my_turn", "action_buttons", "is_animating", "in_settlement", "active_animations")}
        if not changed:
            return fresh

        scale = detector.prepare_controls(image)
        if "animation" in changed:
            fresh["is_animating"], fresh["active_animations"] = detector.detect_control_animation(image, scale)
        if "buttons" in changed:
            fresh["action_buttons"] = detector.detect_control_buttons(image, scale)
            if fresh["action_buttons"]:
                # 槓按鈕會改變箭頭門檻，禁止用舊回合判定；外層會重新跑完整流程。
                return fresh
        if "arrow" in changed or "settlement" in changed:
            fresh["is_my_turn"], fresh["in_settlement"] = detector.detect_turn_and_settlement(
                image, current_scale=scale, kong_prompt=False)
        info["reused_groups"] = [name for name, refresh in (
            ("animation", "animation" in changed), ("buttons", "buttons" in changed),
            ("turn_settlement", "arrow" in changed or "settlement" in changed),
        ) if not refresh]
        if info["reused_groups"]:
            info["controls"] = "partial_hit"
        return fresh

    def reuse_row(self, frame, previous, expected, *, waiting=False, reject_only=False, info=None):
        """一次操作內只複用完全相同的整列暗牌。按鈕、回合、動畫及驗證歷史仍取新幀。"""
        if info is None:
            info = {}
        if not self.hand_reuse or previous is None or self.scan_buttons:
            info["row"] = "no_previous" if previous is None else "disabled"
            return None
        controls = getattr(self.detector, "detect_controls", None)
        verifier = getattr(self.detector, "verifier", None)
        old = previous.state
        if (not callable(controls) or not callable(getattr(verifier, "update", None))
                or not callable(getattr(verifier, "validate_state", None))
                or previous.frame.shape != frame.shape or previous.frame.dtype != frame.dtype
                or old.get("is_animating") is not False or old.get("in_settlement") is not False
                or old.get("active_animations") or old.get("action_buttons") or old.get("reaction_target")):
            info["row"] = "previous_prompt_or_animation" if (
                old.get("is_animating") or old.get("in_settlement") or old.get("active_animations")
                or old.get("action_buttons") or old.get("reaction_target")) else "incompatible"
            return None
        cards = old.get("hand_cards", ())
        boxes = boxes_from_cards(cards, previous.back)
        rows = discard_hand_rows(boxes, frame.shape)
        valid = old.get("validity") or {}
        count = len(boxes)
        drop = [f"Sudden hand count drop: {count + 2} -> {count}"]
        if reject_only:
            # 不可信的失敗幀只可沿用拒絕結論；完整手牌搜尋區變動就重新跑模板。
            if rows is None:
                return None
            top = min(rows.start, max(0, int(frame.shape[0] * .68) - 3))
            if (waiting or not any(c.get("low_confidence") for c in cards)
                    or valid.get("is_valid") is not False or not valid.get("need_recap")
                    or not np.array_equal(previous.frame[top:], frame[top:])):
                return None
        elif rows is None or count != len(cards):
            info["row"] = "invalid_boxes"
            return None
        elif Counter(b.tile for b in boxes) != expected:
            info["row"] = "unexpected_hand"
            return None
        elif (any(c.get("low_confidence") for c in cards)
                or not all(b.tile < 34 and b.confidence >= max(.6, previous.min_confidence) for b in boxes)
                or ((valid.get("is_valid") is not True or valid.get("need_recap"))
                    and (waiting or valid.get("reasons") != drop))):
            info["row"] = "untrusted_hand"
            return None
        elif not np.array_equal(previous.frame[rows], frame[rows]):
            info["row"] = "row_pixels_changed"
            return None
        image, back = normalize_frame(frame, self.base_height)
        if back != previous.back:
            info["row"] = "scale_changed"
            return None
        if (waiting and self.reuse_discard_controls and old.get("is_my_turn") is False
                and old.get("action_buttons") == [] and old.get("active_animations") == []):
            fresh = self._waiting_controls(image, previous, info)
        else:
            info["controls"] = ("disabled" if not self.reuse_discard_controls else
                                "previous_turn" if old.get("is_my_turn") else "missing_flags")
            fresh = controls(image)
        expected_turn = not waiting
        if (fresh.get("is_my_turn") is not expected_turn or fresh.get("is_animating") is not False
                or fresh.get("in_settlement") is not False or fresh.get("active_animations")
                or fresh.get("action_buttons") != []):
            info["row"] = "new_prompt_or_transition"
            return None
        info["row"] = "hit"
        # 成功前不修改歷史，避免回退完整辨識時同一幀計入兩次。
        state = {**fresh, "hand_cards": cards, "verification": verifier.update(cards),
                 "validity": verifier.validate_state(cards, in_settlement=False)}
        return self._finish_detection(frame, image, back, state, False)

    def detect_meld_poll(self, frame, previous):
        """只在所有辨識區逐像素一致時重用模板結果，新幀仍須加入驗證歷史。"""
        verifier = getattr(self.detector, "verifier", None)
        if (verifier is None and previous is not None and not needs_recapture(previous.state)
                and previous.matches(frame)):
            # 無多幀歷史的辨識器沿用原本的穩定畫面比對。
            self.last_state, self.last_back = previous.state, previous.back
            return previous.state, True
        # 動畫從 30% 高度開始，往上留邊給正規化插值。額外掃河牌或反應目標時不沿用。
        top = max(0, int(frame.shape[0] * 0.30) - 3)
        if (previous is None or not previous.state.get("hand_cards") or self.scan_buttons or "reaction_target" in previous.state
                or previous.frame.shape != frame.shape
                or not callable(getattr(verifier, "update", None))
                or not callable(getattr(verifier, "validate_state", None))
                or not np.array_equal(previous.frame[top:], frame[top:])):
            return self.detect(frame), False

        state = previous.state.copy()
        cards = state["hand_cards"]
        state["verification"] = verifier.update(cards)
        state["validity"] = verifier.validate_state(cards, in_settlement=bool(state.get("in_settlement")))
        state.pop("performance", None)  # 舊幀的模板耗時不屬於這次重拍。
        self.last_state, self.last_back = state, previous.back
        return state, True

    def remember_confirmed_meld(self, frame: ConfirmedMeldFrame | None) -> None:
        """把最後一幀已驗證的副露畫面交給下一次整局觀察。"""
        self._confirmed_meld_frame = frame

    def read_pass_prompt(self, frame: np.ndarray) -> tuple[dict[str, Any], float] | None:
        """逾時時讀取過牌提示的棄牌與座位，保留原有的多幀手牌辨識歷史。"""
        self.pass_read_reason = "controls_unavailable"
        detect_controls = getattr(self.detector, "detect_controls", None)
        if detect_controls is None:
            return None
        image, back = normalize_frame(frame, self.base_height)
        state = detect_controls(image)
        if _is_round_over(state) or state.get("is_my_turn"):
            self.pass_read_reason = "round_over" if _is_round_over(state) else "my_turn"
            # 只有回合燈、提示消失及無轉場同時成立，才值得再核對摸牌。
            if (self.pass_read_reason == "my_turn" and state.get("is_my_turn") is True
                    and state.get("in_settlement") is False and state.get("is_animating") is False
                    and not state.get("active_animations") and state.get("action_buttons") == []):
                self.pass_read_reason = "draw_pending"
            return None
        if state.get("is_animating"):
            self.pass_read_reason = "animation"
            return None
        self.pass_read_reason = "no_meld_button"
        if not any(
            button_action(b.get("name", "")) in ("chi", "pong", "kong")
            and b.get("confidence", 0.0) >= MIN_MELD_BUTTON_CONFIDENCE
            for b in state.get("action_buttons", ())
        ):
            return None
        target = self._match_reaction_target(image)
        self.pass_read_reason = "target_unknown" if target is None else "identified"
        if target is None:
            return None
        return {**state, "reaction_target": target}, back

    def detect_for_observation(self, frame: np.ndarray) -> tuple[dict[str, Any], bool]:
        """副露確認只用於下一次觀察；畫面有變時驗證新辨識的暗牌。"""
        confirmed = self._confirmed_meld_frame
        self._confirmed_meld_frame = None
        if confirmed is not None and confirmed.proof_guard is not None:
            # 交叉核對只授權下一張新畫面，重查操作區及視窗，不能延續到別回合。
            if confirmed.proof_guard():
                expected = Counter(int(c["name"]) for c in confirmed.state["hand_cards"])
                fresh = self.reuse_row(frame, confirmed, expected)
                if (fresh is not None and not needs_recapture(fresh) and not fresh.get("action_buttons")
                        and confirmed.proof_guard()):
                    return fresh, True
                if fresh is not None:
                    return {}, False
            return self.detect(frame), False
        if confirmed is not None and confirmed.matches(frame):
            self.last_state, self.last_back = confirmed.state, confirmed.back
            return confirmed.state, True

        window = self.discard_window
        if window is not None and confirmed is None:
            started = time.perf_counter()
            info = {}
            previous, window.previous_row = window.previous_row, None
            state = self.reuse_row(frame, previous, window.expected_row, waiting=True, info=info)
            if state is not None:
                window.row_hits += 1
                path = "row_controls" if info.get("controls") == "full_hit" else "row"
                window.frame_checks.append({**_frame_check(state, path, started), **info})
                return state, False
        # 僅在出牌核對視窗內省略獨立的花牌搜尋。動作提示、終局與牌差仍須讀取新幀。
        read_discard = getattr(self.detector, "detect_discard_state", None)
        if (window is not None and confirmed is None and self.discard_only and not self.scan_buttons
                and self.shadow_buffer is None and callable(read_discard)):
            image, back = normalize_frame(frame, self.base_height)
            state = self._finish_detection(frame, image, back, read_discard(image) or {}, False)
            info["flower_scan"] = False
        else:
            state = self.detect(frame)
        if window is not None and confirmed is None:
            window.frame_checks.append({**_frame_check(state, "full", started), **info})
            window.previous_row = ConfirmedMeldFrame(frame.copy(), state, self.last_back, window.check.minimum)
        if self.shadow_buffer is not None:
            # 後續 snapshot 可能因為多幀未穩定而回傳 None，仍需知道第一幀的實際辨識。
            self.shadow_buffer.append((frame, state, self.last_back))
        # 仍要重辨識變動的畫面，但暗牌已交叉確認過，就不用為出牌再辨識一次。
        hand_confirmed = (
            confirmed is not None
            and confirmed.frame.shape == frame.shape
            and confirmed.can_reuse_hand(state, self.last_back)
        )
        return state, hand_confirmed

    def _match_reaction_target(self, image: np.ndarray) -> dict[str, int | float] | None:
        """在正規化桌面截圖辨識放大提示牌，並依提示的位置推得出牌座位。"""
        import cv2

        def small_gray(source: np.ndarray, scale: float) -> np.ndarray:
            """用同樣的縮圖與灰階處理比對截圖和模板。"""
            resized = cv2.resize(source, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized

        height, width = image.shape[:2]
        scale = 0.35
        if self._reaction_templates is None:
            templates = getattr(self.detector, "templates", {})
            self._reaction_templates = [
                (tile, small_gray(templates[str(tile)], scale * size))
                for tile in range(34) if str(tile) in templates
                for size in (0.85, 0.95, 1.05)
            ]
        if not self._reaction_templates:
            return None

        scores: dict[tuple[int, int], float] = {}
        # 右、上、左提示的中心以視窗比例定位；比對尺度對應已正規化的畫面高度。
        for player, center_x, center_y in ((1, 0.81, 0.44), (2, 0.50, 0.33), (3, 0.19, 0.44)):
            left, right = (round(width * x) for x in (center_x - 0.059, center_x + 0.059))
            top, bottom = (round(height * y) for y in (center_y - 0.105, center_y + 0.105))
            crop = small_gray(image[top:bottom, left:right], scale)
            for tile, template in self._reaction_templates:
                if any(c < t for c, t in zip(crop.shape, template.shape)):
                    continue
                match = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
                score = cv2.minMaxLoc(match)[1]
                key = (tile, player)
                scores[key] = max(scores.get(key, 0.0), score)

        ranked = sorted(scores, key=scores.__getitem__, reverse=True)
        if not ranked:
            return None
        tile, player = ranked[0]
        score = scores[ranked[0]]
        # 同時出現兩個可能的來源時可能正值轉場，等下一幀或過牌。
        ambiguous_seat = any(scores[key] >= 0.72 for key in ranked if key[1] != player)
        runner_up = scores[ranked[1]] if len(ranked) > 1 else 0.0
        if score < 0.72 or score - runner_up < 0.08 or ambiguous_seat:
            return None
        return {"tile": tile, "player_id": player, "confidence": score}

    def hand_boxes(self, frame: np.ndarray) -> list[TileBox]:
        """辨識並回傳牌框，供預覽與診斷使用。"""
        state = self.detect(frame)
        return boxes_from_cards(state.get("hand_cards", []), self.last_back, margin_as_low=self.margin_as_low)

    def checked_hand_boxes(self, frame: np.ndarray) -> list[TileBox] | None:
        """出牌前確認用。回傳 None 讓重拍流程捨棄這一幀。"""
        boxes = self.hand_boxes(frame)
        state = self.last_state
        if needs_recapture(state) or state.get("is_animating") or state.get("in_settlement"):
            return None
        return boxes

    def checked_discard_hand_boxes(
        self, frame: np.ndarray, next_frame: np.ndarray, *, require_pair: bool = False,
    ) -> tuple[list[TileBox], bool] | None:
        """補驗證用。相同手牌列可用第二幀的控制狀態確認，不再重跑模板。"""
        boxes = self.hand_boxes(frame)
        state = self.last_state
        validity = state.get("validity") or {}
        if not _discard_turn_has_ended(state) or validity.get("need_recap") or validity.get("is_valid") is False:
            return None
        # 像素未穩定時，過往歷史不可取代點擊後第二張畫面。
        if not require_pair and (state.get("verification") or {}).get("is_stable") is True:
            return boxes, False

        detect_controls = getattr(self.detector, "detect_controls", None)
        if detect_controls is None or validity.get("is_valid") is not True or next_frame.shape != frame.shape:
            return None
        rows = discard_hand_rows(boxes, frame.shape)
        if rows is None or not np.array_equal(frame[rows], next_frame[rows]):
            return None
        image, _ = normalize_frame(next_frame, self.base_height)
        if not _discard_turn_has_ended(detect_controls(image)):
            return None
        return boxes, True

    def discard_controls_change(self, frame: np.ndarray) -> str | None:
        """重驗新幀的操作條件。回傳阻擋沿用的原因，保留上一幀的手牌觀察。"""
        image, _ = normalize_frame(frame, self.base_height)
        fresh = self.detector.detect_controls(image)
        if fresh["in_settlement"]:
            return "fresh_settlement"
        if fresh["is_animating"]:
            return "fresh_animation"
        if not fresh["is_my_turn"]:
            return "fresh_turn_indicator_missing"
        previous_buttons = [(item["name"], item["bbox"]) for item in self.last_state.get("action_buttons", ())]
        fresh_buttons = [(item["name"], item["bbox"]) for item in fresh["action_buttons"]]
        if fresh_buttons != previous_buttons:
            return "action_buttons_changed"
        return None

    def is_round_over_frame(self, frame: np.ndarray) -> bool:
        """驗證逾時時只讀結算訊號，保留手牌觀察歷史和原始診斷影像。"""
        detect_controls = getattr(self.detector, "detect_controls", None)
        if detect_controls is None:
            return False
        image, _ = normalize_frame(frame, self.base_height)
        return _is_round_over(detect_controls(image))

    def flower_boxes(self) -> list[TileBox]:
        return boxes_from_cards(
            self.last_state.get("flower_cards", []), self.last_back, zone="flower", margin_as_low=False
        )

    def button_boxes(self) -> list[ButtonBox]:
        return boxes_from_buttons(self.last_state.get("action_buttons", []), self.last_back)


class VisionObserver:
    """GameRunner 的 observe_fn：只讀畫面（不讀測試後端）。"""

    def __init__(
        self,
        capture_fn: Callable[[], Any],
        vision: DetectorVision,
        *,
        meld_count_fn: Callable[[], int] | None = None,
        require_turn_indicator: bool = True,
        hand_size: int = ITAIWANMJ16.hand_size,
        startup_timeout: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.capture_fn = capture_fn
        self.vision = vision
        self.meld_count_fn = meld_count_fn
        self.require_turn_indicator = require_turn_indicator
        self.hand_size = hand_size
        self._clock = clock
        self._startup_timeout = startup_timeout
        self._startup_deadline = None
        self._waiting_guard = None

    def remember_waiting(self, tiles, guard):
        """僅保存已核對的等待訊號，絕不快取可以操作的牌框或按鈕。"""
        melds = self.meld_count_fn() if self.meld_count_fn else 0
        if classify_hand(tiles, hand_size=self.hand_size, meld_count=melds) == HAND_WAITING:
            self._waiting_guard = guard

    def snapshot(self) -> Snapshot | None:
        waiting, self._waiting_guard = self._waiting_guard, None
        if waiting is not None and waiting() is None:
            return Snapshot(PHASE_WAITING, detail={"confirmed_discard": True})
        if self._startup_timeout and self._startup_deadline is None:
            self._startup_deadline = self._clock() + self._startup_timeout
        frame = self.capture_fn()
        if frame is None:
            return None

        draw_check = getattr(self.vision, "draw_check", None)
        if draw_check and draw_check(frame):
            # 攤牌時張數會劇變，在寫入多幀手牌歷史之前直接收尾。
            return Snapshot(PHASE_OVER, detail={"round_draw": True},
                            data={"active_animations": ["anim_round_draw"]})
        state, meld_hand_reused = self.vision.detect_for_observation(frame)
        if not state:
            return None

        boxes = boxes_from_cards(state.get("hand_cards", []), self.vision.last_back, margin_as_low=False)
        tiles = [b.tile for b in boxes]
        actions = sorted({b.action for b in self.vision.button_boxes()})
        melds = self.meld_count_fn() if self.meld_count_fn else 0
        status = classify_hand(tiles, hand_size=self.hand_size, meld_count=melds)

        my_turn = bool(state.get("is_my_turn")) or not self.require_turn_indicator
        # 第一個有效觀察前，補花、發牌或多幀尚未穩定只重拍。擷取失敗仍回傳 None。
        transition = bool(state.get("is_animating")) or status not in (HAND_MY_TURN, HAND_WAITING)
        if self._startup_timeout and not _is_round_over(state):
            if needs_recapture(state) or transition or (my_turn and status == HAND_WAITING and not actions):
                expired = self._clock() >= self._startup_deadline
                if expired:
                    self._startup_timeout = 0
                return Snapshot(PHASE_WAITING, detail={"transient": True, "startup_timeout": expired})
            self._startup_timeout = 0
        if _is_round_over(state):
            phase = PHASE_OVER
        elif needs_recapture(state):
            # 交給 GameRunner 重拍。回傳 waiting 會清除同一畫面的防重點擊紀錄。
            return None
        elif state.get("is_animating"):
            phase = PHASE_WAITING  # 動畫中不動作
        elif my_turn and status == HAND_MY_TURN:
            phase = PHASE_MY_TURN
        elif status == HAND_MY_TURN and "pass" in actions:
            # 自己的槓提示可能遮住箭頭；不能當成別家打牌後的過牌提示。
            phase = PHASE_WAITING
        elif actions:
            phase = PHASE_REACTION
        else:
            phase = PHASE_WAITING

        target = state.get("reaction_target") if phase == PHASE_REACTION else None
        fingerprint = (phase, tuple(sorted(tiles)), tuple(actions))
        if target:
            fingerprint += (target["tile"], target["player_id"])
        return Snapshot(
            phase=phase,
            fingerprint=fingerprint,
            detail={
                "hand_count": len(tiles),
                "hand_status": status,
                "is_my_turn": bool(state.get("is_my_turn")),
                "buttons": actions,
                "stable": bool((state.get("verification") or {}).get("is_stable", True)),
                **({"transient": True} if transition or (status == HAND_MY_TURN and not my_turn) else {}),
                **({"meld_hand_reused": True} if meld_hand_reused else {}),
                **({"reaction_target": target} if target else {}),
            },
            data=state,
        )
