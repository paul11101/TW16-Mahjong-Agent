"""用實機畫面的目標牌決定單一吃、碰，並以暗牌變化驗證結果。"""

from collections import Counter, deque
from dataclasses import dataclass
from typing import NamedTuple

from src.common.schemas import ActionType
from src.control.errors import (
    ERR_ACTION_TIMEOUT,
    ERR_CAPTURE_FAILED,
    ERR_CONTROLLER_NOT_RUNNING,
    ERR_FRAME_SIZE_CHANGED,
    ERR_WINDOW_NOT_FOREGROUND,
)
from src.control.game_profile import HAND_WAITING, DesktopWinds, classify_hand
from src.control.state_guard import check_state
from src.control.verifier import VerifyResult, frame_diff_ratio
from src.control.vision_adapter import ConfirmedMeldFrame, boxes_from_cards, discard_hand_rows, needs_recapture
from src.rules.game_state import Meld
from src.rules.legal_actions import LegalActionGenerator
from src.strategy.adapters import actions_to_legal_actions, game_state_to_observation
from src.strategy.interfaces import LegalAction
from src.strategy.meld_policy import simulate_meld


MELD_ACTIONS = frozenset({ActionType.CHI, ActionType.PONG})


class MeldPrompt(NamedTuple):
    """辨識到的棄牌、出牌者與完整暗牌，兩次觀察須一致。"""

    tile: int
    player_id: int
    hand: tuple[int, ...]


def read_meld_prompt(data, back, seat, meld_count, min_confidence):
    """只接受其他玩家打牌的畫面及可信的暗牌計數。"""
    target = data.get("reaction_target")
    if not target or any(data.get(flag) for flag in ("is_my_turn", "is_animating", "in_settlement")):
        return None
    tile, player = target["tile"], target["player_id"]
    if not 0 <= tile < 34 or not 0 <= player < 4 or player == seat or meld_count >= 5:
        return None

    boxes = boxes_from_cards(data.get("hand_cards", ()), back)
    hand = tuple(sorted(box.tile for box in boxes))
    if any(box.confidence < min_confidence for box in boxes):
        return None
    if classify_hand(hand, meld_count=meld_count) != HAND_WAITING:
        return None
    if not check_state(hand, hand, meld_count=meld_count).ok:
        return None
    return MeldPrompt(tile, player, hand)


def response_options(prompt, seat, *, can_win=False):
    """讓模型篩選與選單核對共用合法組合。"""
    rules = LegalActionGenerator().get_response_actions(
        list(prompt.hand), prompt.tile, is_previous_player=(prompt.player_id + 1) % 4 == seat,
        can_win_honin=can_win,
    )
    return actions_to_legal_actions(rules)


def choose_single_meld(
    prompt, buttons, own_melds, policy, game_id, seat, *, desktop_winds: DesktopWinds = DesktopWinds(),
    confirmed_kong: bool = False,
    record_round: bool = False, multi_chi: bool = False,
):
    """預設限單一組合，具備選單核對時才開放多組吃牌。"""
    observed_copies = prompt.hand.count(prompt.tile) + sum(
        meld.tiles.count(prompt.tile) for meld in own_melds
    )
    if observed_copies >= 4:
        return None
    legal = response_options(prompt, seat, can_win=record_round and "win" in buttons)
    counts = Counter(action.action for action in legal)
    if record_round:
        # 不能把多組吃牌刪成只剩過，或先強制胡再把它記成模型自由選擇。
        choices = [a for a in legal if a.action.value in buttons]
        if not choices or {a.action.value for a in choices} != buttons:
            return None
    else:
        choices = [
            action for action in legal
            if action.action == ActionType.PASS or (
                confirmed_kong and "kong" in buttons and action.action == ActionType.KONG
                and action.kong_type == "ming" and counts[ActionType.KONG] == 1
            ) or (
                action.action in MELD_ACTIONS and action.action.value in buttons
                and (counts[action.action] == 1 or (multi_chi and action.action == ActionType.CHI))
            )
        ]
        if len(choices) == 1:
            return None

    state = desktop_winds.make_state(game_id, prompt.hand, seat=seat)
    state.current_turn = prompt.player_id
    state.players[seat].melds = list(own_melds)
    state.players[prompt.player_id].discards = [prompt.tile]
    observation = desktop_winds.apply_to(game_state_to_observation(state, seat))
    decision = policy.decide(observation, choices)
    if decision.action not in choices:
        raise ValueError("反應策略回傳的動作不在當前畫面可執行的候選中")
    if record_round:
        selected = decision.action.action
        if (counts[selected] != 1 or ("win" in buttons and selected != ActionType.WIN)
                or (selected == ActionType.KONG and not confirmed_kong)):
            return None
    return decision


@dataclass(frozen=True)
class ExpectedMeld:
    """成功副露後，自己應保留的暗牌與新增的副露。"""

    meld: Meld
    remaining: tuple[int, ...]

    @classmethod
    def from_action(cls, action: LegalAction, prompt: MeldPrompt):
        """沿用策略的模擬移除吃、碰所需的兩張手牌。"""
        remaining = simulate_meld(prompt.hand, action)
        meld = Meld(
            meld_type=action.action, tiles=list(action.tiles),
            from_player=prompt.player_id,
        )
        return cls(meld, remaining)

    def matches(self, hand):
        """畫面上的牌種及各牌張數須符合預計剩下的暗牌。"""
        return Counter(self.remaining) == Counter(hand)


def _face_match(before, old, frame, new):
    """只在同尺寸牌框內比對牌面中央，排除邊框；純色、模糊或尺寸變動均不採信。"""
    import cv2
    import numpy as np

    if (old.w, old.h) != (new.w, new.h) or min(old.w, old.h) < 32:
        return None
    dx, dy = old.w // 10, old.h // 10
    face = before[old.y+dy:old.y+old.h-dy, old.x+dx:old.x+old.w-dx, :3]
    area = frame[new.y:new.y+new.h, new.x:new.x+new.w, :3]
    if face.std(axis=(0, 1)).max() < 25:
        return None
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, face, cv2.TM_CCOEFF_NORMED))
    if score >= .995 and abs(x-dx) <= 3 and abs(y-dy) <= 3:
        return score
    return None


class MeldVerifier:
    """接到共用動作執行器，連續兩次看見預期暗牌後才確認副露。"""

    def __init__(
        self, expected, controller, vision, frame_size, meld_count, *,
        min_confidence, attempts, poll_interval, sleep, clock, foreground_check, base_verifier,
        before_frame=None, keep_frames=False, hand_before=None, proof_state=None, proof_region=None,
    ):
        self.proof_state = proof_state
        self.proof_region = proof_region
        self.generation = getattr(controller, "pause_count", None)
        self.hand_before = hand_before
        self.before_frame = before_frame
        self.poll_details = []
        self.frames = deque(maxlen=6 if keep_frames else 0)
        self.expected = expected
        self.controller = controller
        self.vision = vision
        self.frame_size = frame_size
        self.meld_count = meld_count
        self.min_confidence = min_confidence
        self.attempts = max(2, attempts)
        self.poll_interval = poll_interval
        self.sleep = sleep
        self.clock = clock
        self.foreground_check = foreground_check
        self.base_verifier = base_verifier
        self.confirmed_frame: ConfirmedMeldFrame | None = None

    def _current(self):
        """交叉核對不得跨暫停、失焦或移動視窗。"""
        return (self.controller.is_running and self.generation == getattr(self.controller, "pause_count", None)
                and (not self.foreground_check or self.foreground_check())
                and self.proof_region is not None and self.proof_region())

    def _proof(self, frame, data, hand, low, detail):
        """僅碰牌後唯一的分差警告可用原牌面佐證，不能更改牌種或掩蓋其他警告。"""
        before = self.proof_state
        if (before is None or self.hand_before is None or self.expected.meld is None
                or not getattr(self.vision, "hand_reuse", False)
                or not callable(getattr(getattr(self.vision.detector, "verifier", None), "validate_state", None))
                or self.expected.meld.meld_type != ActionType.PONG
                or self.before_frame is None or self.before_frame.shape != frame.shape
                or before.get("is_my_turn") is not False or before.get("is_animating") is not False
                or before.get("in_settlement") is not False or before.get("active_animations")
                or frame.ndim != 3 or frame.shape[2] < 3 or len(low) != 1
                or not self.expected.matches(hand) or hand.count(low[0]) != 1
                or not check_state(hand, hand, meld_count=self.meld_count).ok
                or data.get("is_my_turn") is not True or data.get("is_animating") is not False
                or data.get("in_settlement") is not False or data.get("action_buttons") != []
                or data.get("active_animations") or data.get("reaction_target")
                or (data.get("verification") or {}).get("is_stable") is not True
                or (data.get("validity") or {}).get("reasons") != ["Low confidence detected in hand slots"]
                or (before.get("verification") or {}).get("is_stable") is not True
                or (before.get("validity") or {}).get("is_valid") is not True
                or needs_recapture(before) or not self._current()):
            return None
        cards = data["hand_cards"]
        old = boxes_from_cards(before["hand_cards"], self.vision.last_back)
        boxes = boxes_from_cards(cards, self.vision.last_back, margin_as_low=False)
        flags = [c for c in cards if c.get("low_confidence")]
        minimum = max(.6, self.min_confidence)
        if (len(cards) != len(boxes) or len(old) != len(before["hand_cards"])
                or len(flags) != 1 or not .02 <= flags[0].get("margin", 0) < .03
                or int(flags[0]["name"]) != low[0] or not flags[0]["confidence"] >= .75
                or not all(b.confidence >= minimum for b in old + boxes)
                or discard_hand_rows(old, frame.shape) is None or discard_hand_rows(boxes, frame.shape) is None
                or Counter(b.tile for b in old) != Counter(self.hand_before)
                or sum(b.tile == low[0] for b in old) != 1):
            return None
        consumed = Counter(self.hand_before) - Counter(hand)
        tiles = self.expected.meld.tiles
        if len(tiles) != 3 or len(set(tiles)) != 1 or consumed != Counter({tiles[0]: 2}):
            return None
        source = next(b for b in old if b.tile == low[0])
        target = next(b for b in boxes if b.tile == low[0])
        if source.confidence < .85:
            return None
        score = _face_match(self.before_frame, source, frame, target)
        if score is None:
            return None
        detail.update(face_score=round(score, 6), proof_tile=low[0])
        return tuple((b.tile, b.x, b.y, b.w, b.h) for b in boxes)

    def prepare(self, point):
        """沿用擷取基準影像時的視窗位置／大小檢查。"""
        return self.base_verifier is None or self.base_verifier.prepare(point)

    def wait(self, timeout=None):
        """確認兩幀暗牌；畫面沒變時沿用第一幀的辨識，失焦或逾時則失敗。"""
        start = self.clock()
        self.confirmed_frame = None
        self.poll_details.clear()
        self.frames.clear()
        previous = None
        proof_last = None
        matched_last = False
        last_draw = None
        change_ratio = 0.0
        detect_poll = getattr(self.vision, "detect_meld_poll", None)
        shadow = getattr(self.vision, "hand_shadow", None)
        if shadow is not None:
            window = shadow.window("meld", self.expected.remaining, self.min_confidence)
            generation = getattr(self.controller, "pause_count", None)
        region_guard = getattr(self.base_verifier, "region_guard", None)

        def result(polls, error=None):
            """回傳共用執行器預期的驗證結果。"""
            return VerifyResult(
                change_ratio > 0 or error is None, error is None, (self.clock() - start) * 1000,
                polls, change_ratio, error,
            )

        polls = 0
        for _ in range(self.attempts):
            self.sleep(self.poll_interval)
            if not self.controller.is_running:
                return result(polls, ERR_CONTROLLER_NOT_RUNNING)
            if self.foreground_check is not None and not self.foreground_check():
                return result(polls, ERR_WINDOW_NOT_FOREGROUND)
            if region_guard and not region_guard():
                return result(polls, ERR_FRAME_SIZE_CHANGED)
            started = self.clock()
            frame = self.controller.capture()
            captured = self.clock()
            polls += 1
            detail = dict(poll=polls, capture_ms=round((captured - started) * 1000, 2),
                          detect_ms=0.0, reason="capture_failed")
            self.poll_details.append(detail)
            if frame is None:
                return result(polls, ERR_CAPTURE_FAILED)
            if self.frames.maxlen:
                self.frames.append((polls, frame))
            detail["reason"] = "size_changed"
            if self.frame_size is not None and (frame.shape[1], frame.shape[0]) != self.frame_size:
                return result(polls, ERR_FRAME_SIZE_CHANGED)
            if self.before_frame is not None and self.before_frame.shape == frame.shape:
                # 變化比例僅供診斷，不能取代暗牌驗證。
                change_ratio = frame_diff_ratio(self.before_frame, frame, downsample=8)
                detail["change_ratio"] = change_ratio
            started = self.clock()

            # 低信心牌的第二次佐證必須是獨立完整辨識，不接受相同畫面快取。
            data = None
            reject_only = False
            if getattr(self.vision, "hand_reuse", False) and previous is not None:
                reject_only = (proof_last is None and previous.state.get("is_my_turn") is True
                               and (previous.state.get("verification") or {}).get("is_stable") is True
                               and any(c.get("low_confidence") for c in previous.state.get("hand_cards", ())))
                data = self.vision.reuse_row(frame, previous, Counter(self.expected.remaining),
                                             reject_only=reject_only)
            if data is not None:
                reused = True
                detail["row_reused"] = True
                if reject_only:
                    detail["reject_only"] = True
            elif proof_last is not None or (self.proof_state is not None and previous is not None
                                           and any(c.get("low_confidence") for c in previous.state.get("hand_cards", ()))):
                data, reused = self.vision.detect(frame), False
            else:
                data, reused = detect_poll(frame, previous) if detect_poll else (self.vision.detect(frame), False)
            if getattr(self.vision, "hand_reuse", False):
                if not self.controller.is_running or self.generation != getattr(self.controller, "pause_count", None):
                    return result(polls, ERR_CONTROLLER_NOT_RUNNING)
                if self.foreground_check and not self.foreground_check():
                    return result(polls, ERR_WINDOW_NOT_FOREGROUND)
                if (region_guard and not region_guard()) or (self.proof_region and not self.proof_region()):
                    return result(polls, ERR_FRAME_SIZE_CHANGED)
            detail.update(detect_ms=round((self.clock() - started) * 1000, 2), reused=reused)
            if shadow is not None:
                interrupted = (not self.controller.is_running
                               or generation != getattr(self.controller, "pause_count", None))
                detail["hand_shadow"] = window.observe(
                    (frame, data, self.vision.last_back), cached=reused, interrupted=interrupted,
                )
            boxes = boxes_from_cards(data.get("hand_cards", ()), self.vision.last_back)
            hand = tuple(sorted(box.tile for box in boxes))
            low = [box.tile for box in boxes if not box.confidence >= self.min_confidence]
            missing = list((Counter(self.expected.remaining) - Counter(hand)).elements())
            extra = list((Counter(hand) - Counter(self.expected.remaining)).elements())
            detail.update(hand_count=len(hand), missing=missing, extra=extra, low_tiles=low,
                          my_turn=bool(data.get("is_my_turn")), animating=bool(data.get("is_animating")),
                          settlement=bool(data.get("in_settlement")), recap=needs_recapture(data),
                          validity=(data.get("validity") or {}).get("reasons", []))
            # 也可能是漏辨；只留下線索，不補登棄牌或宣告副露成功。
            if len(missing) == 1 and not extra:
                detail["possible_discard_tile"] = missing[0]
            reason = next((name for name, blocked in (
                ("settlement", detail["settlement"]), ("animation", detail["animating"]),
                ("not_my_turn", not detail["my_turn"]), ("low_confidence", low or (reused and reject_only)),
                ("hand_mismatch", not self.expected.matches(hand)),
            ) if blocked), None)
            if not reason and not check_state(hand, hand, meld_count=self.meld_count).ok:
                reason = "invalid_hand"
            proof = None
            if reason == "low_confidence" and not reused:
                proof = self._proof(frame, data, hand, low, detail)
            if proof is not None and proof == proof_last:
                import numpy as np
                rows = discard_hand_rows(boxes, frame.shape)
                if np.array_equal(previous.frame[rows], frame[rows]) and self._current():
                    # 只建立整合端交接副本。原始辨識和歷史保留低信心標記。
                    cards = [dict(c, low_confidence=False) for c in data["hand_cards"]]
                    checked = dict(data, hand_cards=cards,
                                   validity=self.vision.detector.verifier.validate_state(cards))
                    if not needs_recapture(checked):
                        self.confirmed_frame = ConfirmedMeldFrame(
                            frame, checked, self.vision.last_back, self.min_confidence, self._current)
                        detail["reason"] = "confirmed_by_face"
                        return result(polls)
            proof_last = proof
            previous = ConfirmedMeldFrame(frame, data, self.vision.last_back, self.min_confidence)
            # 吃碰未消耗原牌且多摸一張。只縮短失敗等待，不能推定副露成功或重點。
            draw = None
            if (self.hand_before is not None and reason == "hand_mismatch" and not detail["recap"]
                    and not data.get("action_buttons") and not data.get("active_animations")
                    and not data.get("reaction_target")
                    and (data.get("verification") or {}).get("is_stable") is True
                    and (data.get("validity") or {}).get("is_valid") is True
                    and len(hand) == len(data["hand_cards"]) == len(self.hand_before) + 1
                    and all(box.confidence >= max(.6, self.min_confidence) for box in boxes)
                    and not (Counter(self.hand_before) - Counter(hand))
                    and check_state(hand, hand, meld_count=self.meld_count - 1).ok):
                draw = hand
                if draw == last_draw:
                    detail.update(reason=reason, early_stop="unchanged_hand_plus_draw")
                    return result(polls, ERR_ACTION_TIMEOUT)
            last_draw = draw
            if reason:
                detail["reason"] = reason
                if not getattr(getattr(self.vision, "detector", None), "verifier", None):
                    previous = None
                matched_last = False
                continue
            # 副露第一幀的張數驟降可能是正常變化，仍要等下一幀穩定才能放行。
            if matched_last and not detail["recap"]:
                self.confirmed_frame = previous
                detail["reason"] = "confirmed"
                return result(polls)
            detail["reason"] = "recapture" if detail["recap"] else "first_match"
            matched_last = True
        return result(polls, ERR_ACTION_TIMEOUT)
