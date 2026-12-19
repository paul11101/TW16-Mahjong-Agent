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
from src.control.vision_adapter import ConfirmedMeldFrame, boxes_from_cards, needs_recapture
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


def choose_single_meld(
    prompt, buttons, own_melds, policy, game_id, seat, *, desktop_winds: DesktopWinds = DesktopWinds(),
    confirmed_kong: bool = False,
    record_round: bool = False,
):
    """只執行唯一組合；收集時先讓模型看到完整的可見合法選項。"""
    observed_copies = prompt.hand.count(prompt.tile) + sum(
        meld.tiles.count(prompt.tile) for meld in own_melds
    )
    if observed_copies >= 4:
        return None
    rules = LegalActionGenerator().get_response_actions(
        list(prompt.hand), prompt.tile, is_previous_player=(prompt.player_id + 1) % 4 == seat,
        can_win_honin=record_round and "win" in buttons,
    )
    legal = actions_to_legal_actions(rules)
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
                and counts[action.action] == 1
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


class MeldVerifier:
    """接到共用動作執行器，連續兩次看見預期暗牌後才確認副露。"""

    def __init__(
        self, expected, controller, vision, frame_size, meld_count, *,
        min_confidence, attempts, poll_interval, sleep, clock, foreground_check, base_verifier,
        before_frame=None, keep_frames=False,
    ):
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
        matched_last = False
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

            data, reused = detect_poll(frame, previous) if detect_poll else (self.vision.detect(frame), False)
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
                ("not_my_turn", not detail["my_turn"]), ("low_confidence", low),
                ("hand_mismatch", not self.expected.matches(hand)),
            ) if blocked), None)
            if not reason and not check_state(hand, hand, meld_count=self.meld_count).ok:
                reason = "invalid_hand"
            previous = ConfirmedMeldFrame(frame, data, self.vision.last_back, self.min_confidence)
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
