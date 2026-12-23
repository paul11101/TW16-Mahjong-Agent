"""P0 手牌列影子診斷。只保存上一幀的牌列副本，不將資料送回辨識或決策。"""
from collections import Counter
from dataclasses import dataclass
import time

import numpy as np

from src.control.vision_adapter import boxes_from_cards, discard_hand_rows


class HandShadow:
    """每局彙總，不同操作絕不共用牌列。"""

    def __init__(self):
        self.totals = {kind: Counter() for kind in ("discard", "meld")}

    def window(self, kind, expected, minimum):
        """建立一次出牌或吃碰的觀察範圍。"""
        return _Window(self.totals[kind], kind, Counter(expected), max(.6, minimum))

    def summary(self):
        """主 JSONL 保留兩條路徑和零樣本欄位，不將零樣本表示為零命中率。"""
        results = {}
        for kind, total in self.totals.items():
            pairs = total["pairs"]
            results[kind] = {
                "pairs": pairs, "candidates": total["candidates"], "mismatches": total["mismatches"],
                "score_only": total["score_only"],
                "other_mismatches": total["mismatches"] - total["score_only"],
                "candidate_rate": round(total["candidates"] / pairs, 5) if pairs else None,
                "existing_cache": total["existing_cache"], "errors": total["errors"],
                "cost_ms": round(total["cost_ms"], 4),
            }
        return results

    def lines(self):
        """命中率以首幀以外的觀察為分母，另列未取得獨立結果的次數。"""
        for kind, label in (("discard", "出牌"), ("meld", "吃碰")):
            total = self.totals[kind]
            pairs, hits = total["pairs"], total["candidates"]
            rate = f"{hits / pairs:.1%}" if pairs else "-"
            yield (f"手牌影子 {label}：候選 {hits}/{pairs}（{rate}），"
                   f"僅分數差 {total['score_only']}，其他差異 {total['mismatches'] - total['score_only']}，"
                   f"原快取 {total['existing_cache']}，"
                   f"診斷錯誤 {total['errors']}，額外計算共 {total['cost_ms']:.2f} ms")


@dataclass
class _Row:
    """只保留與判斷有關的不可變欄位和獨立像素，不引用原始辨識字典。"""
    shape: tuple
    scale: float
    rows: slice
    pixels: np.ndarray
    signature: dict


def _signature(cards):
    """含排序、原始座標與分數，避免只看牌數就漏掉錯牌或低信心變化。"""
    return {key: tuple(tuple(c[key]) if key == "bbox" else c.get(key) for c in cards)
            for key in ("name", "bbox", "confidence", "low_confidence", "margin")}


class _Window:
    """比較相鄰兩次原始辨識；不呼叫 detector、verifier 或滑鼠。"""

    def __init__(self, total, kind, expected, minimum):
        self.total = total
        self.kind = kind
        self.expected = expected
        self.minimum = minimum
        self.previous = None
        self.block = "first"
        self.index = 0
        self.last_time = None

    def observe(self, sample, *, cached=False, interrupted=False):
        """錯誤只寫入診斷；先清除舊資料，失敗時不能跨幀命中。"""
        start = time.perf_counter()
        self.index += 1
        old, reason = self.previous, self.block
        self.previous = None
        self.block = "no_previous"
        info = {"frame": self.index, "candidate": False}
        if self.last_time is not None:
            info["interval_ms"] = round((start - self.last_time) * 1000, 2)
            self.total["pairs"] += 1
        self.last_time = start
        try:
            if interrupted:
                reason = "interrupted"
            elif cached:
                reason = "existing_cache"
                self.total["existing_cache"] += 1
            elif sample is None:
                reason = "missing"
            else:
                frame, state, scale = sample
                cards = state.get("hand_cards") or ()
                signature = _signature(cards)
                if old is not None:
                    if old.shape != frame.shape:
                        reason = "size_changed"
                    elif old.scale != scale:
                        reason = "scale_changed"
                    elif not np.array_equal(old.pixels, frame[old.rows]):
                        reason = "row_changed"
                    else:
                        # 先用舊幀及像素決定候選，不能用新辨識結果提前剔除錯例。
                        diff = [k for k in signature if signature[k] != old.signature[k]]
                        reason = "mismatch" if diff else "match"
                        info.update(candidate=True, differences=diff)
                        if diff:
                            # 不用 epsilon 忽略小數；極小變化也可能跨過信心門檻。
                            scores = signature["confidence"]
                            prior = old.signature["confidence"]
                            if len(scores) == len(prior):
                                changes = [(float(a), float(b)) for a, b in zip(prior, scores)]
                                crossed = any((a >= self.minimum) != (b >= self.minimum) for a, b in changes)
                                info.update(threshold_changed=crossed,
                                            max_confidence_delta=max(abs(a-b) for a, b in changes),
                                            score_only=not crossed and set(diff) <= {"confidence", "margin"})
                self.block = self._remember(frame, state, scale, cards, signature)
                info["source_status"] = self.block
        except Exception as exc:
            # 影子模式即使遇到缺欄位，也不應中止已送出的正式操作。
            self.previous = None
            self.block = "diagnostic_error"
            reason = "diagnostic_error"
            info.update(candidate=False, error=type(exc).__name__)
            self.total["errors"] += 1
        if info["candidate"]:
            self.total["candidates"] += 1
            self.total["mismatches"] += int(reason == "mismatch")
            self.total["score_only"] += int(info.get("score_only", False))
        cost = (time.perf_counter() - start) * 1000
        self.total["cost_ms"] += cost
        info.update(reason=reason, cost_ms=round(cost, 4))
        return info

    def _remember(self, frame, state, scale, cards, signature):
        """前一幀可尚未多幀穩定，但必須已符合目標暗牌，不能拿錯牌當複核。"""
        if state.get("is_animating") is not False or state.get("in_settlement") is not False:
            return "transition"
        boxes = boxes_from_cards(cards, scale)
        rows = discard_hand_rows(boxes, frame.shape)
        if rows is None or len(boxes) != len(cards):
            return "invalid_boxes"
        if not all(b.tile < 34 and b.confidence >= self.minimum for b in boxes):
            return "low_confidence"
        if Counter(b.tile for b in boxes) != self.expected:
            return "unexpected_hand"
        valid = state.get("validity") or {}
        if valid.get("is_valid") is not True or valid.get("need_recap"):
            # 吃碰首幀少兩張是預期變化，只作影子樣本，正式驗證仍照常要求新幀。
            count = len(boxes)
            if self.kind != "meld" or valid.get("reasons") != [f"Sudden hand count drop: {count + 2} -> {count}"]:
                return "invalid_state"
        self.previous = _Row(frame.shape, scale, rows, frame[rows].copy(), signature)
        return "ready"
