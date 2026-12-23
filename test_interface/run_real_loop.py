"""正式遊戲（愛台灣打麻將）連續出牌：依畫面出牌，反應回合可點胡或取消。

事前準備（同 run_real_game）：桌面版遊戲固定視窗、手動模式、不要最小化或被擋住；
遊戲若以系統管理員執行，PowerShell 也要用系統管理員。
可在牌桌上其他玩家的回合啟動。使用模型時會先載入並暖機，再開始倒數與切換視窗。

用法（專案根目錄）：
    python -m test_interface.run_real_loop --delay 3
    python -m test_interface.run_real_loop --delay 3 --max-steps 5          # 最多 5 次動作
    python -m test_interface.run_real_loop --delay 3 --auto-melds           # 從自己還沒有副露的牌局開始

目前限制：
- --auto-melds 支援可確認單一組合的吃、碰、槓。槓鈕可用性不明時暫停。
- 點擊驗證逾時時，將最近一次觀察與暫停畫面存到日誌資料夾。
- 熱鍵：Ctrl+Alt+P 暫停、Ctrl+Alt+R 繼續、Ctrl+Alt+S 停止；滑鼠移到螢幕左上角觸發 failsafe。
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

# CLI 入口才量測載入時間，避免測試或長時間 import 被算成啟動耗時。
_IMPORT_START = time.perf_counter() if __name__ == "__main__" else None

import numpy as np

from src.common.logger import AppLogger
from src.control.errors import ERR_ACTION_TIMEOUT
from src.control.event_log import log_info
from src.control.game_profile import ITAIWANMJ16, DesktopWinds, add_desktop_wind_args
from src.control.draw_banner import DrawBanner
from src.control.game_runner import GameRunner, PHASE_MY_TURN, PHASE_REACTION, PHASE_WAITING
from src.control.util import p95
from src.control.hotkeys import DEFAULT_BINDINGS, HotkeyWatcher
from src.control.hand_shadow import HandShadow
from src.control.mouse import CountingMouse, MouseController, RepeatClickMouse
from src.control.pipeline import EventIds
from src.control.real_round import RoundRecorder, configure_recording
from src.control.state_guard import StateGuard
from src.control.tile_mapper import TileMapper
from src.control.vision_adapter import (
    DetectorVision, VisionObserver, boxes_from_cards, changed_action_areas, discard_hand_rows,
    normalize_frame,
)
from src.control.vision_turns import make_vision_turns
from src.control.window import WindowNotFoundError
from src.control.model_adapter import add_policy_args, policy_from_args
from src.control.step_trace import add_trace_args, make_tracer
from src.perception.detector import MahjongDetector
from src.strategy.action_policy import ActionPolicy
from test_interface.live_common import (
    add_action_args,
    add_common_args,
    controller_session,
    open_session,
)


@contextmanager
def single_button_click(mouse):
    """按鈕一律單點，含自己回合的暗槓、加槓。離開後還原出牌次數。"""
    previous = mouse.times
    mouse.times = 1
    try:
        yield
    finally:
        mouse.times = previous


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="正式遊戲連續出牌")
    add_common_args(parser)
    add_action_args(parser)
    add_desktop_wind_args(parser)
    parser.set_defaults(title=ITAIWANMJ16.title_contains, max_retries=0)
    parser.add_argument("--template-workers", type=int, choices=(1, 2, 4, 6, 8), default=1,
                        help="同一區域的模板比對執行緒數，1 維持循序比對")
    parser.add_argument("--templates", default="data/samples")
    parser.add_argument("--min-conf", type=float, default=0.6)
    parser.add_argument("--move-duration", type=float, default=0.0)
    parser.add_argument("--clicks", type=int, default=ITAIWANMJ16.discard_clicks, choices=(1, 2))
    parser.add_argument("--click-gap", type=float, default=0.25)
    parser.add_argument("--repeat-hover", action="store_true", help="雙擊同一張牌時第二下也重新移動並懸停")
    parser.add_argument("--hover-delay", type=float, default=0.15,
                        help="移動到牌上後，等幾秒讓遊戲收到 hover 再點擊（0 = 不等）")
    parser.add_argument("--no-confirm", action="store_true", help="不做第二次辨識確認（較快、較不保險）")
    reactions = parser.add_mutually_exclusive_group()
    reactions.add_argument("--no-react", action="store_true", help="不點反應按鈕")
    reactions.add_argument(
        "--auto-melds", action="store_true",
        help="依策略自動吃、碰、槓（單一組合，從自己尚未副露時啟動，槓鈕須確認可點）",
    )
    parser.add_argument("--multi-chi", action="store_true",
                        help="搭配 --auto-melds 與重拍，核對多組吃牌選單（不適用於經驗收集）")
    parser.add_argument("--refresh-attempts", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=40, help="最多執行幾次動作（含反應）")
    parser.add_argument("--poll", type=float, default=0.3, help="觀察間隔秒數")
    parser.add_argument("--advance-timeout", type=float, default=8.0, help="出牌後畫面多久沒前進就暫停")
    parser.add_argument("--idle-timeout", type=float, default=90.0, help="多久沒輪到自己就暫停（0 = 不限）")
    parser.add_argument("--pause-timeout", type=float, default=120.0)
    parser.add_argument("--no-hotkeys", action="store_true")
    parser.add_argument("--fast-meld", action="store_true",
                        help="搭配 --auto-melds 快速重拍吃碰，連續確認原手牌加摸牌時提前回報失敗")
    parser.add_argument("--hand-reuse", action="store_true",
                        help="核對相同暗牌列、碰牌牌面交叉驗證及背景儲存反應截圖")
    parser.add_argument("--hand-shadow", action="store_true",
                        help="唯讀比較出牌、吃碰的相鄰手牌列，不改用快取或新增辨識")
    parser.add_argument("--record-round", action="store_true", help="收集完整真人桌模型輸入，結算後確認淨分")
    parser.add_argument("--table-id", help="同桌沿用同一代號，與模型組約定訓練或保留桌")
    add_policy_args(parser)
    add_trace_args(parser, venue="real_table")
    return parser


def _save_image(path, image):
    """在獨立工作執行緒編碼 PNG，寫入失敗交給主程式回報。"""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("PNG encoding failed")
    path.write_bytes(encoded.tobytes())


def _end_signals(detector, image):
    """只需動畫及結算訊號。槓提示只影響回合箭頭門檻，這裡不使用箭頭結果。"""
    if not all(callable(getattr(detector, name, None)) for name in (
            "prepare_controls", "detect_control_animation", "detect_turn_and_settlement")):
        return detector.detect_controls(image)
    scale = detector.prepare_controls(image)
    _, animations = detector.detect_control_animation(image, scale)
    _, settlement = detector.detect_turn_and_settlement(image, current_scale=scale, kong_prompt=False)
    return dict(active_animations=animations, in_settlement=settlement)


def wait_for_settlement(controller, vision, current, shape, report, *, timeout=5.0,
                        clock=time.monotonic, sleep=time.sleep):
    """只讀新畫面的控制區。胡牌和自摸動畫只作線索，須看到結算或流局。"""
    controls = getattr(vision.detector, "detect_controls", None)
    if not callable(controls):
        report("settlement_wait_end", reason="controls_unavailable")
        return None
    deadline = clock() + timeout
    streak = 0
    polls = 0
    reason = "timeout"
    while clock() < deadline:
        if not controller.observation_current or not current():
            reason = "interrupted"
            break
        frame = controller.capture()
        if frame is None or frame.shape[:2] != shape:
            reason = "capture_failed" if frame is None else "size_changed"
            break
        if not controller.observation_current or not current():
            reason = "interrupted"
            break
        draw_check = getattr(vision, "draw_check", None)
        if draw_check and draw_check(frame):
            if controller.observation_current and current() and clock() < deadline:
                report("settlement_wait_end", reason="round_draw", polls=polls + 1)
                return frame
            break
        image, _ = normalize_frame(frame, vision.base_height)
        state = _end_signals(vision.detector, image)
        polls += 1
        if not controller.observation_current or not current():
            reason = "interrupted"
            break
        if clock() >= deadline:
            break
        animations = state.get("active_animations") or []
        # 既有流局橫幅可直接收尾。結算按鈕則要求連續兩張新畫面，避免過場誤判。
        draw = "anim_round_draw" in animations
        settlement = state.get("in_settlement") is True
        streak = streak + 1 if settlement else 0
        report("settlement_poll", poll=polls, settlement=settlement, animations=animations,
               win_animation=bool({"anim_hu", "anim_zimo"}.intersection(animations)), streak=streak)
        if draw or streak >= 2:
            report("settlement_wait_end", reason="round_draw" if draw else "settlement", polls=polls)
            return frame
        # 首次看到結算後加快複核，仍需另一張獨立的前景截圖。
        interval = .05 if streak else .25
        sleep(max(0., min(interval, deadline - clock())))
    report("settlement_wait_end", reason=reason, polls=polls)
    return None


def discard_cache_summary(records):
    """只統計出牌後第二幀起的重拍；第一幀尚無可比對的舊畫面。"""
    checks = [frame for step in records for frame in step.detail.get("frame_checks", [])[1:]]
    if not checks:
        return None
    hits = Counter(f.get("controls") for f in checks if f.get("row") == "hit")
    regions = Counter(name for f in checks for name in f.get("changed_regions", ()))
    reasons = Counter(f.get("row", "no_snapshot") for f in checks if f.get("row") != "hit")
    arrows = [f for f in checks if "arrow_only" in f]
    arrow_only = sum(f["arrow_only"] for f in arrows)
    blue = sum(f["arrow_only"] and f.get("blue_arrow", False) for f in arrows)
    return (f"出牌重拍 {len(checks)} 幀，手牌沿用 {sum(hits.values())}，"
            f"控制區全數沿用 {hits['full_hit']}、部分沿用 {hits['partial_hit']}，"
            f"區域變動 {dict(regions)}，僅箭頭區變動 {arrow_only}/{len(arrows)}（見藍箭頭 {blue}），"
            f"手牌未沿用原因 {dict(reasons)}")


class _TurnTiming:
    """只量連續拍到我方提示的影格，不推測遊戲倒數開始時間。"""

    def __init__(self, controller, clock=time.perf_counter):
        self.controller = controller
        self.clock = clock
        self.first = None
        self.paced = False

    def capture(self):
        """記錄擷取區間，沿用既有擷取次數。"""
        self.start = self.clock()
        frame = self.controller.capture()
        if frame is not None:
            self.captured = self.clock()
        return frame

    def observe(self, observer):
        """只採計本次擷取的辨識結果，暫停、漏幀或失去提示即切斷。"""
        self.paced = False
        self.captured = None
        generation = self.controller.pause_count
        previous = observer.vision.last_state
        first, self.first = self.first, None
        snap = observer.snapshot()
        end = self.clock()
        state = observer.vision.last_state
        if (self.captured is None or not state or state is previous
                or generation != self.controller.pause_count or not self.controller.observation_current):
            return snap
        signal = bool(state.get("is_my_turn"))
        valid = state.get("validity") or {}
        unstable = (state.get("verification") or {}).get("is_stable") is False
        waiting = snap is not None and snap.phase == PHASE_WAITING
        if not state.get("is_animating") and not valid.get("need_recap") and valid.get("is_valid") is not False:
            self.paced = ((waiting and not snap.detail.get("transient"))
                          or (signal and unstable and (snap is None or waiting)))
        if not signal or (snap is not None and snap.phase not in (PHASE_MY_TURN, PHASE_WAITING)):
            return snap
        if first is None or self.generation != generation:
            first = self.captured
            self.generation = generation
            self.frames = 0
            self.detect = self.capture_time = 0.0
        else:
            self.capture_time += self.captured - self.start
        self.frames += 1
        self.detect += end - self.captured
        if snap is None or waiting:
            self.first = first
        else:
            # 起點為首張提示幀擷取完成，故只計入後續重拍的擷取時間。
            elapsed = end - first
            snap.detail.update(turn_frames=self.frames, turn_observe_ms=round(elapsed * 1000, 2),
                               turn_detect_ms=round(self.detect * 1000, 2),
                               turn_capture_ms=round(self.capture_time * 1000, 2),
                               turn_gap_ms=round((elapsed - self.detect - self.capture_time) * 1000, 2))
        return snap


def main() -> int:
    main_start = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args()
    configure_recording(parser, args)
    desktop_winds = DesktopWinds(dealer=args.dealer, round_wind=args.round_wind)

    policy_start = time.perf_counter()
    if args.policy == "baseline":
        policy = ActionPolicy(include_candidate_scores=False)
    else:
        print("正在載入並暖機模型…", flush=True)
        try:
            policy = policy_from_args(args)
        except RuntimeError as exc:
            print(f"❌ {exc}")
            return 1
        print(f"模型 {policy.strategy_version} 已載入。", flush=True)
        if getattr(policy, "startup_ms", None):
            print(f"模型載入分段(ms) {policy.startup_ms}", flush=True)

    model_startup = getattr(policy, "startup_ms", None)
    if args.record_round:
        print(f"收集真人桌 {args.table_id.strip()}。請從發牌前啟動，結算後回到終端機輸入本局淨分。")
    session_start = time.perf_counter()
    session = open_session(args)
    if session is None:
        return 1
    vision_start = time.perf_counter()
    game_id = "realloop_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    record_path = f"{args.log_dir}/{game_id}.game.json"
    recorder = None
    if args.record_round:
        recorder = RoundRecorder(policy, args.log_dir, game_id, args.table_id)
        policy = recorder
    vision = DetectorVision(
        MahjongDetector(template_dir=args.templates), scan_reaction_target=args.auto_melds,
        scan_record_targets=args.record_round,
    )
    vision.hand_reuse = args.hand_reuse
    vision.discard_only = args.hand_reuse and not args.record_round and not args.hand_shadow
    vision.reuse_discard_controls = args.hand_reuse
    if args.hand_shadow:
        vision.hand_shadow = HandShadow()
    own_melds = [] if args.auto_melds else None
    mouse_start = time.perf_counter()
    raw_mouse = MouseController(duration=args.move_duration, hover_delay=args.hover_delay)
    raw_mouse.warmup()
    raw_mouse.click_spans = []
    ready = time.perf_counter()
    startup = dict(
        imports=None if _IMPORT_START is None else round((main_start - _IMPORT_START) * 1000),
        arguments=round((policy_start - main_start) * 1000),
        policy=round((session_start - policy_start) * 1000),
        window=round((vision_start - session_start) * 1000),
        vision=round((mouse_start - vision_start) * 1000),
        mouse=round((ready - mouse_start) * 1000),
    )
    print(f"啟動分段(ms) 模組 {startup['imports']}、參數 {startup['arguments']}、"
          f"策略載入與暖機 {startup['policy']}、視窗 {startup['window']}、"
          f"視覺初始化 {startup['vision']}、滑鼠 {startup['mouse']}", flush=True)
    repeat_mouse = RepeatClickMouse(raw_mouse, args.clicks, gap=args.click_gap)
    repeat_mouse.reuse_hover = not args.repeat_hover
    mouse = CountingMouse(repeat_mouse)

    pool = ThreadPoolExecutor(max_workers=args.template_workers) if args.template_workers > 1 else nullcontext()
    writer = ThreadPoolExecutor(max_workers=1) if args.hand_reuse else nullcontext()
    # 只有支援生命週期管理的擷取器才保留資源，退出或發生例外時都會釋放。
    capture_scope = getattr(session.capturer, "reuse_backend", nullcontext)
    with pool as executor, AppLogger(log_dir=args.log_dir, game_id=game_id) as logger, writer as images, capture_scope():
        if executor is not None:
            vision.detector.template_executor = executor
        ids = EventIds()
        log_info(logger, ids.next, game_id, "vision_settings", template_workers=args.template_workers,
                 discard_only=vision.discard_only,
                 startup_ms=startup, model_startup_ms=model_startup,
                 hand_reuse=args.hand_reuse, fast_meld=args.fast_meld, hand_shadow=args.hand_shadow)
        with controller_session(args, game_id, session, logger=logger, mouse=mouse) as (
            controller, verifier, retry,
        ):
            controller.click_foreground_check = session.locator.is_foreground
            mapper = TileMapper(frame_size=(session.width, session.height))
            guard = StateGuard(controller, game_id=game_id, next_event_id=ids.next, logger=logger)
            last_observed_frame = None
            turn_timing = _TurnTiming(controller)

            def capture_for_observation():
                """保留最近一次辨識的原始畫面，供逾時前後比對。"""
                nonlocal last_observed_frame
                last_observed_frame = None  # 擷取例外時不可誤存上一張
                last_observed_frame = turn_timing.capture()
                return last_observed_frame

            def game_over_after_action():
                """逾時後確認終局，保留最後一次正常觀察，供需要暫停時存圖。"""
                if not session.locator.is_foreground():
                    return False
                frame = controller.capture()
                if frame is None:
                    return False
                return bool((vision.draw_check and vision.draw_check(frame)) or vision.is_round_over_frame(frame))

            def discard_frame_unchanged(frame):
                """比對整排手牌，再以新截圖確認回合、按鈕和視窗座標。"""
                previous = last_observed_frame
                boxes = boxes_from_cards(vision.last_state.get("hand_cards", ()), vision.last_back)
                rows = discard_hand_rows(boxes, frame.shape)
                details = {}
                if previous is None:
                    reason = "observed_capture_missing"
                elif previous.shape != frame.shape:
                    reason = "frame_size_changed"
                    details = {"before_shape": previous.shape, "fresh_shape": frame.shape}
                elif rows is None:
                    reason = "hand_row_unavailable"
                elif not np.array_equal(previous[rows], frame[rows]):
                    reason = "hand_row_changed"
                    if args.trace:
                        details = {"hand_rows": [rows.start, rows.stop],
                                   "frame_size": [frame.shape[1], frame.shape[0]],
                                   "changed_areas": changed_action_areas(previous, frame)}
                else:
                    try:
                        if session.locator.locate() == session.region:
                            reason = vision.discard_controls_change(frame)
                            if reason is None:
                                return True
                        else:
                            reason = "window_region_changed"
                    except WindowNotFoundError:
                        reason = "window_not_found"
                if args.trace:
                    log_info(logger, ids.next, game_id, "hand_refresh_reuse_missed", reason=reason, **details)
                return False

            def discard_region_current():
                """完整畫面驗證也須防止視窗移動後讀到其他區域。"""
                try:
                    return session.locator.locate() == session.region
                except WindowNotFoundError:
                    return False

            observer = VisionObserver(
                capture_for_observation, vision,
                startup_timeout=10.0,
                meld_count_fn=(lambda: len(own_melds)) if own_melds is not None else None,
            )
            pending_images = []

            def finish_images(wait=False):
                """只由主執行緒寫日誌，收尾等待所有圖片並回報實際寫入結果。"""
                while pending_images and (wait or pending_images[0][1].done()):
                    path, job = pending_images.pop(0)
                    try:
                        job.result()
                    except Exception as exc:
                        print(f"截圖寫入失敗 {path.name}：{exc}")
                        log_info(logger, ids.next, game_id, "debug_image_failed", image=path.name, error=str(exc))
                    else:
                        kind = "discard_poll_saved" if path.name.startswith(f"{game_id}_discard_") else "debug_image_saved"
                        log_info(logger, ids.next, game_id, kind, image=path.name)

            def queue_image(path, image):
                """保留所有故障畫面，佇列滿時先排空以限制記憶體。"""
                finish_images()
                if len(pending_images) >= 10:
                    finish_images(wait=True)
                pending_images.append((path, images.submit(_save_image, path, image)))

            failures = deque(maxlen=3)
            incident = 0

            def current():
                """避免把其他視窗當作結算證據。"""
                return session.locator.is_foreground() and discard_region_current()

            template = getattr(vision.detector, "templates", {}).get("anim_round_draw")
            if template is not None:
                banner = DrawBanner(template, vision.base_height)

                def check_draw(frame):
                    """只採用本次觀察、同尺寸、同一前景視窗的流局動畫。"""
                    if frame.shape[:2] != (session.height, session.width):
                        return False
                    match = banner.match(frame)
                    if not match or not controller.observation_current or not current():
                        return False
                    log_info(logger, ids.next, game_id, "round_draw_detected", **match)
                    return True

                vision.draw_check = check_draw

            def observe():
                """只暫存連續失敗的原始影像，正常觀察不額外擷取或寫檔。"""
                if vision.discard_window is not None:
                    # 待核對棄牌有獨立守衛及診斷，不列入主迴圈的連續失敗。
                    return turn_timing.observe(observer)
                try:
                    snap = turn_timing.observe(observer)
                except Exception as exc:
                    failures.append((None, dict(reason="exception", error=type(exc).__name__)))
                    raise
                if snap is not None:
                    failures.clear()
                    return snap
                frame = last_observed_frame
                if frame is None or not controller.observation_current or not current():
                    failures.append((None, dict(reason="capture_failed" if frame is None else "interrupted")))
                    return None
                state = vision.last_state or {}
                valid = state.get("validity") or {}
                stable = (state.get("verification") or {}).get("is_stable")
                reason = ("invalid_hand" if valid.get("need_recap") or valid.get("is_valid") is False
                          else "unstable" if stable is False else "no_snapshot")
                failures.append((frame, dict(reason=reason, stable=stable, validity=valid.get("reasons", []),
                                             hand_count=len(state.get("hand_cards") or ()),
                                             animations=state.get("active_animations") or [])))
                return None

            def probe_failures(discard_budget=None):
                """在三次失敗後保留診斷，讀取控制區直到明確終局或交回原暫停流程。"""
                nonlocal incident
                incident += 1
                source = "discard_end" if discard_budget is not None else "observe"
                prefix = Path(args.log_dir) / f"{game_id}_{source}_{incident}"

                def report(kind, **fields):
                    """同一次失敗的圖片、辨識原因和終局結果共用編號。"""
                    log_info(logger, ids.next, game_id, kind, incident=incident, probe=source, **fields)

                def save(label, frame):
                    """證據寫入失敗不應改變終局判定。"""
                    path = prefix.with_name(f"{prefix.name}_{label}.png")
                    try:
                        if args.hand_reuse:
                            queue_image(path, frame)
                        else:
                            _save_image(path, frame)
                        return path.name
                    except Exception as exc:
                        report("debug_image_failed", image=path.name, error=str(exc))
                        return None

                final = None
                try:
                    if discard_budget is not None:
                        # 出牌核對不會寫入一般觀察失敗佇列，僅用新截圖確認流局或連續結算。
                        report("discard_end_wait", budget_ms=round(discard_budget * 1000))
                        final = wait_for_settlement(controller, vision, current,
                                                    (session.height, session.width), report,
                                                    timeout=discard_budget)
                        return final is not None
                    if not failures or failures[-1][0] is None:
                        report("settlement_wait_end", reason="no_fresh_frame")
                        return False
                    final = wait_for_settlement(controller, vision, current, (session.height, session.width), report)
                    return final is not None
                finally:
                    for index, (frame, info) in enumerate(failures, 1):
                        name = save(index, frame) if frame is not None else None
                        report("observe_failure", attempt=index, image=name, **info)
                    failures.clear()
                    if final is not None:
                        report("settlement_evidence", image=save("end", final))

            turns = make_vision_turns(
                controller, vision, mapper, guard, session.region,
                game_id=game_id, ids=ids, logger=logger,
                policy=policy, desktop_winds=desktop_winds,
                foreground_check=session.locator.is_foreground,
                verifier=verifier, retry=retry,
                confirm=not args.no_confirm, min_confidence=args.min_conf,
                refresh_attempts=args.refresh_attempts,
                click_reactions=not args.no_react,
                record_round=args.record_round,
                own_melds=own_melds, multi_chi=getattr(args, "multi_chi", False),
                single_click=lambda: single_button_click(repeat_mouse),
                debug_dir=args.log_dir, queue_image=queue_image if images is not None else None,
                discard_frame_unchanged=discard_frame_unchanged,
                trace_discard_reuse=args.trace,
                verify_discard=True, defer_discard=True, discard_observer=observer,
                discard_region_guard=discard_region_current,
                reaction_frame_fn=(lambda: last_observed_frame) if args.fast_meld else None,
            )
            react = turns[PHASE_REACTION]

            def react_once(snap):
                """反應按鈕一律單點，避免第二下落在剛變化的畫面。"""
                with single_button_click(repeat_mouse):
                    return react(snap)

            turns[PHASE_REACTION] = react_once
            tracer = make_tracer(args, game_id, controller.capture, policy)
            if tracer is not None:
                turns = tracer.wrap_all(turns)
            if recorder is not None:
                turns = {phase: recorder.wrap(fn) for phase, fn in turns.items()}
            pause_count = 0

            def on_pause(error):
                """儲存暫停畫面，出牌或反應逾時時也保留先前的觀察畫面。"""
                import cv2

                nonlocal pause_count
                if not current():
                    return  # 失焦或視窗移動時，不擷取其他視窗作為暫停證據。
                pause_count += 1
                prefix = Path(args.log_dir) / f"{game_id}_pause_{pause_count}_{error or 'pause'}"
                frame = controller.capture()
                if frame is None:
                    return
                image = np.ascontiguousarray(frame).copy()
                for b in mapper.boxes:
                    cv2.rectangle(image, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 0), 2)
                if mouse.points:
                    sx, sy = mouse.points[-1]
                    cv2.circle(image, (sx - session.region.left, sy - session.region.top), 14, (0, 0, 255), 3)
                images = [(prefix.with_suffix(".png"), image)]
                if error == ERR_ACTION_TIMEOUT and last_observed_frame is not None:
                    images.append((prefix.with_name(f"{prefix.name}_before.png"), last_observed_frame))
                for path, screenshot in images:
                    if args.hand_reuse:
                        queue_image(path, screenshot)
                        continue
                    encoded, png = cv2.imencode(".png", screenshot)
                    if not encoded:
                        raise OSError(f"無法編碼暫停畫面：{path}")
                    path.write_bytes(png.tobytes())
                    print(f"📷 已存畫面：{path}")

            runner = GameRunner(
                controller, game_id=game_id, click_spans=raw_mouse.click_spans,
                observe_fn=observe, turn_fns=turns,
                observe_failure_probe=probe_failures,
                discard_end_probe=probe_failures,
                logger=logger, next_event_id=ids.next, record_path=record_path,
                poll_interval=args.poll, advance_timeout=args.advance_timeout,
                paced_poll=lambda: turn_timing.paced,
                idle_timeout=args.idle_timeout or None, pause_timeout=args.pause_timeout,
                max_steps=args.max_steps, on_pause=on_pause,
                strategy_version=getattr(policy, "strategy_version", None),
                game_over_probe=game_over_after_action,
            )

            watcher = None
            if not args.no_hotkeys:
                watcher = HotkeyWatcher(controller, on_trigger=lambda name: print(f"⌨ 熱鍵：{name}"))
                keys = {k: "+".join(v).upper() for k, v in DEFAULT_BINDINGS.items()}
                print(f"熱鍵：暫停 {keys['pause']}、繼續 {keys['resume']}、停止 {keys['stop']}")
                watcher.start()
            try:
                summary = runner.run()
            finally:
                if watcher is not None:
                    watcher.close()
                finish_images(wait=True)
            if args.hand_shadow:
                log_info(logger, ids.next, game_id, "hand_shadow_summary", **vision.hand_shadow.summary())

    s = summary
    rate = "-" if s.ui_success_rate is None else f"{s.ui_success_rate:.1%}"
    print()
    print(f"牌局：finished={s.finished} reason={s.reason} 耗時 {s.duration_s:.1f}s")
    print(f"動作：完成 {s.completed}、略過 {s.skipped}、失敗 {s.failed}、人工介入 {s.interventions}")
    print(f"UI 動作 {s.ui_actions} 次，成功 {s.ui_success}（{rate}），畫面驗證通過 {s.verified_actions}")
    print(f"點擊動作 {s.physical_clicks} 次（出牌 {args.clicks} 下、反應每個按鈕 1 下），多餘動作 {s.extra_clicks} 次")
    if s.error_codes:
        print(f"錯誤碼：{s.error_codes}")
    if s.latencies_ms:
        print("每次動作 latency(ms)：" + ", ".join(f"{v:.0f}" for v in s.latencies_ms))
    if s.latency_p95_ms is not None:
        print(f"latency p95：{s.latency_p95_ms:.0f} ms（樣本 {len(s.latencies_ms)}，企劃書要求 ≤ 2000）")
    for label, discard in (("出牌", True), ("反應", False)):
        samples = [r.detail for r in runner.records if "ready_to_click_ms" in r.detail
                   and (r.action_id or "").startswith("discard_") == discard]
        if samples:
            parts = []
            for key, name in (("ready_to_click_ms", "快照就緒至首點"), ("click_span_ms", "點擊段"),
                              ("post_click_ms", "末點返回至步驟結束")):
                values = [row[key] for row in samples]
                parts.append(f"{name} {sum(values)/len(values):.0f}/{p95(values):.0f}")
            print(f"{label}分段 平均/p95(ms)（{len(samples)} 筆）" + "、".join(parts))
    signals = [r.detail for r in runner.records if "signal_to_click_ms" in r.detail]
    if signals:
        parts = []
        for key, label in (("signal_to_click_ms", "首次拍到提示至首點"), ("turn_observe_ms", "提示至就緒"),
                           ("turn_detect_ms", "辨識與判定"), ("turn_capture_ms", "後續擷取"),
                           ("turn_gap_ms", "幀間等待與其他"), ("turn_prepare_ms", "就緒後出牌準備")):
            values = [row[key] for row in signals if key in row]
            if values:
                parts.append(f"{label} {sum(values)/len(values):.0f}/{p95(values):.0f}（{len(values)} 筆）")
        print("出牌首點 平均/p95(ms) " + "、".join(parts))
    if args.hand_reuse:
        checks = [f for step in runner.records for f in step.detail.get("frame_checks", ())
                  if f.get("flower_scan") is False and "ms" in f]
        if checks:
            times = [f["ms"] for f in checks]
            print(f"出牌核對未掃花牌 {len(times)} 幀，辨識平均/p95(ms) "
                  f"{sum(times)/len(times):.0f}/{p95(times):.0f}")
    if args.hand_reuse and (cache_summary := discard_cache_summary(runner.records)):
        print(cache_summary)
    print(f"JSONL：{args.log_dir}/{game_id}.jsonl")
    if args.hand_shadow:
        for line in vision.hand_shadow.lines():
            print(line)
    print(f"可回放紀錄：{record_path}")
    print(f"  查看：python -m src.control.game_runner {record_path}")
    if recorder is not None:
        try:
            recorder.finish(s)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            print(f"未產生可交付的 round：{exc}。請保留原始紀錄，勿提交草稿。")
            return 1
    return 0 if s.finished and s.interventions == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
