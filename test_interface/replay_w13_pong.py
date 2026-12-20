"""離線重播 161207 九筒碰牌。只讀本機截圖，不連接真人桌或滑鼠。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from src.common.schemas import ActionType
from src.control.vision_adapter import DetectorVision, VisionObserver
from src.control.vision_melds import ExpectedMeld, MeldVerifier
from src.perception.detector import MahjongDetector
from src.rules.game_state import Meld


def load(suffix):
    """以原始尺寸讀取同局截圖。"""
    path = Path("logs") / f"realloop_20261220_161207_{suffix}.png"
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"無法解碼 {path}")
    return frame


def replay(enabled):
    """以同一張點擊前存圖暖機兩次，依序送入實際截圖，無等待或實體輸入。"""
    vision = DetectorVision(MahjongDetector(), scan_reaction_target=True)
    vision.hand_reuse = enabled
    original = load("react_1_pong")
    frames = iter([load(f"meld_decision_run_0029_poll_{i}") for i in range(1, 7)])
    hand = (4, 6, 6, 19, 19, 21, 22, 23, 25, 11, 12, 15, 17, 17, 33, 23)
    # 碰前手牌以實際辨識及日誌的牌種張數相互核對，保留重複牌。
    expected = ExpectedMeld(Meld(meld_type=ActionType.PONG, tiles=[17]*3, from_player=3),
                            tuple(t for t in hand if t != 17))
    ctrl = SimpleNamespace(is_running=True, pause_count=0, capture=lambda: next(frames))
    with ThreadPoolExecutor(4) as pool:
        vision.detector.template_executor = pool
        vision.detect(original)
        before = vision.detect(original)
        if sorted(int(c["name"]) for c in before["hand_cards"]) != sorted(hand):
            raise ValueError("碰前手牌與存檔不符")
        verifier = MeldVerifier(
            expected, ctrl, vision, (original.shape[1], original.shape[0]), 1,
            min_confidence=.6, attempts=6, poll_interval=0, sleep=lambda _: None,
            clock=perf_counter, foreground_check=lambda: True, base_verifier=None,
            before_frame=original, hand_before=hand, proof_state=before if enabled else None,
            proof_region=lambda: True)
        result = verifier.wait()
        print(f"hand_reuse={enabled} polls={result.polls} elapsed={result.elapsed_ms:.0f} ms")
        for row in verifier.poll_details:
            print(row["poll"], row["reason"], row.get("face_score", "-"))
        if not enabled:
            if result.error != "ACTION_TIMEOUT" or result.polls != 6:
                raise RuntimeError("未重現原始逾時，請核對模板與版本")
            return
        if not result.verified or result.polls != 3 or verifier.poll_details[-1]["reason"] != "confirmed_by_face":
            raise RuntimeError("未通過第三幀交叉核對")
        vision.remember_confirmed_meld(verifier.confirmed_frame)
        snap = VisionObserver(ctrl.capture, vision, meld_count_fn=lambda: 1).snapshot()
        if not snap or snap.phase != "my_turn" or snap.detail["hand_count"] != 14 or not snap.detail.get("meld_hand_reused"):
            raise RuntimeError("下一張新畫面未能交接")
        print("my_turn 14，未執行出牌")


if __name__ == "__main__":
    replay(False)
    replay(True)
