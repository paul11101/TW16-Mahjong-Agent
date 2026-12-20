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
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.common.logger import AppLogger
from src.control.errors import ERR_ACTION_TIMEOUT
from src.control.event_log import log_info
from src.control.game_profile import ITAIWANMJ16, DesktopWinds, add_desktop_wind_args
from src.control.game_runner import GameRunner, PHASE_REACTION
from src.control.hotkeys import DEFAULT_BINDINGS, HotkeyWatcher
from src.control.hand_shadow import HandShadow
from src.control.mouse import CountingMouse, MouseController, RepeatClickMouse
from src.control.pipeline import EventIds
from src.control.real_round import RoundRecorder, configure_recording
from src.control.state_guard import StateGuard
from src.control.tile_mapper import TileMapper
from src.control.vision_adapter import (
    DetectorVision, VisionObserver, boxes_from_cards, changed_action_areas, discard_hand_rows,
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
    parser.add_argument("--hover-delay", type=float, default=0.15,
                        help="移動到牌上後，等幾秒讓遊戲收到 hover 再點擊（0 = 不等）")
    parser.add_argument("--no-confirm", action="store_true", help="不做第二次辨識確認（較快、較不保險）")
    reactions = parser.add_mutually_exclusive_group()
    reactions.add_argument("--no-react", action="store_true", help="不點反應按鈕")
    reactions.add_argument(
        "--auto-melds", action="store_true",
        help="依策略自動吃、碰、槓（單一組合，從自己尚未副露時啟動，槓鈕須確認可點）",
    )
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


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_recording(parser, args)
    desktop_winds = DesktopWinds(dealer=args.dealer, round_wind=args.round_wind)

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

    if args.record_round:
        print(f"收集真人桌 {args.table_id.strip()}。請從發牌前啟動，結算後回到終端機輸入本局淨分。")
    session = open_session(args)
    if session is None:
        return 1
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
    if args.hand_shadow:
        vision.hand_shadow = HandShadow()
    own_melds = [] if args.auto_melds else None
    raw_mouse = MouseController(duration=args.move_duration, hover_delay=args.hover_delay)
    raw_mouse.warmup()
    repeat_mouse = RepeatClickMouse(raw_mouse, args.clicks, gap=args.click_gap)
    mouse = CountingMouse(repeat_mouse)

    pool = ThreadPoolExecutor(max_workers=args.template_workers) if args.template_workers > 1 else nullcontext()
    writer = ThreadPoolExecutor(max_workers=1) if args.hand_reuse else nullcontext()
    with pool as executor, AppLogger(log_dir=args.log_dir, game_id=game_id) as logger, writer as images:
        if executor is not None:
            vision.detector.template_executor = executor
        ids = EventIds()
        log_info(logger, ids.next, game_id, "vision_settings", template_workers=args.template_workers,
                 hand_reuse=args.hand_reuse, fast_meld=args.fast_meld, hand_shadow=args.hand_shadow)
        with controller_session(args, game_id, session, logger=logger, mouse=mouse) as (
            controller, verifier, retry,
        ):
            controller.click_foreground_check = session.locator.is_foreground
            mapper = TileMapper(frame_size=(session.width, session.height))
            guard = StateGuard(controller, game_id=game_id, next_event_id=ids.next, logger=logger)
            last_observed_frame = None

            def capture_for_observation():
                """保留最近一次辨識的原始畫面，供逾時前後比對。"""
                nonlocal last_observed_frame
                last_observed_frame = controller.capture()
                return last_observed_frame

            def game_over_after_action():
                """逾時後確認終局，保留最後一次正常觀察，供需要暫停時存圖。"""
                if not session.locator.is_foreground():
                    return False
                frame = controller.capture()
                return frame is not None and vision.is_round_over_frame(frame)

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
                        log_info(logger, ids.next, game_id, "debug_image_saved", image=path.name)

            def queue_image(path, image):
                """保留所有故障畫面，佇列滿時先排空以限制記憶體。"""
                finish_images()
                if len(pending_images) >= 10:
                    finish_images(wait=True)
                pending_images.append((path, images.submit(_save_image, path, image)))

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
                own_melds=own_melds,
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
                controller, game_id=game_id,
                observe_fn=observer.snapshot, turn_fns=turns,
                logger=logger, next_event_id=ids.next, record_path=record_path,
                poll_interval=args.poll, advance_timeout=args.advance_timeout,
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
    print(f"點擊動作 {s.physical_clicks} 次（出牌 {args.clicks} 下、反應 1 下），多餘動作 {s.extra_clicks} 次")
    if s.error_codes:
        print(f"錯誤碼：{s.error_codes}")
    if s.latencies_ms:
        print("每次動作 latency(ms)：" + ", ".join(f"{v:.0f}" for v in s.latencies_ms))
    if s.latency_p95_ms is not None:
        print(f"latency p95：{s.latency_p95_ms:.0f} ms（樣本 {len(s.latencies_ms)}，企劃書要求 ≤ 2000）")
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
