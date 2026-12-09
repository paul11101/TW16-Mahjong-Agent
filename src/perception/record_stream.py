import argparse
import glob
import json
import os
import time
import tracemalloc
import cv2
from src.perception.detector import MahjongDetector
from src.perception.screen_capture import capture_screen


def record_frames(
    save_dir="data/raw/w11_day3_stream",
    count=30,
    interval=0.5,
    monitor_number=1,
    offline_sim=False,
):
    """
    W11 Day 3 連續抓幀與資源監控（相容原版 record_frames 介面）：
    固定間隔錄製真人桌（或離線串流測試），逐幀記錄時間、手牌區/按鈕區低信心統計、
    漏抓間隔與程序記憶體峰值，並輸出 stream_log.json 供 Day 4 重播分析。
    """
    os.makedirs(save_dir, exist_ok=True)
    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)

    sim_frames = []
    if offline_sim:
        sim_frames = sorted(glob.glob("data/raw/game_stream_02/*.png"))
        if not sim_frames:
            print("❌ 找不到離線測試圖庫 data/raw/game_stream_02/*.png")
            return
        count = len(sim_frames)
        print(f"=== [W11 Day 3 離線流程驗證] 共 {count} 張，間隔 {interval} 秒 ===")
    else:
        print(f"=== 準備開始連拍採樣（共 {count} 張，間隔 {interval} 秒）===")
        print("請在 3 秒內切換到遊戲視窗...")
        time.sleep(3)

    tracemalloc.start()

    records = []
    drop_intervals = []
    last_ok_ts = None

    hand_readable_frames = 0
    hand_low_conf_frames = 0
    btn_readable_frames = 0
    btn_low_conf_frames = 0

    start_time = time.perf_counter()

    for i in range(1, count + 1):
        loop_t0 = time.perf_counter()

        if offline_sim:
            frame = cv2.imread(sim_frames[i - 1])
        else:
            frame = capture_screen(monitor_number=monitor_number)

        now_ts = time.perf_counter()
        fname = f"frame_{i:04d}.png"
        filename = os.path.join(save_dir, fname)

        if frame is None:
            print(f"[{i}/{count}] ⚠️ 漏抓/空畫面：{fname}")
            records.append({
                "step": i,
                "file": fname,
                "timestamp": round(now_ts - start_time, 3),
                "captured": False,
                "error_type": "capture_failed",
            })
            time.sleep(interval)
            continue

        # 計算漏抓間隔（若相鄰成功幀間隔超過 1.5 倍預期間隔則記為異常間隔）
        if last_ok_ts is not None:
            gap = now_ts - last_ok_ts
            if gap > interval * 1.5:
                drop_intervals.append(round(gap, 3))
        last_ok_ts = now_ts

        cv2.imwrite(filename, frame)
        state = detector.detect_full_state(frame, scan_secondary_rois=False)

        hand_cards = state.get("hand_cards", [])
        buttons = state.get("buttons", [])

        # 分區統計：手牌區
        hand_has_low = any(c.get("low_confidence", False) for c in hand_cards)
        if len(hand_cards) > 0:
            hand_readable_frames += 1
            if hand_has_low:
                hand_low_conf_frames += 1

        # 分區統計：按鈕區
        btn_has_low = any(b.get("low_confidence", False) for b in buttons)
        if len(buttons) > 0:
            btn_readable_frames += 1
            if btn_has_low:
                btn_low_conf_frames += 1

        records.append({
            "step": i,
            "file": fname,
            "timestamp": round(now_ts - start_time, 3),
            "captured": True,
            "hand_cards": [c["name"] for c in hand_cards],
            "hand_low_conf": hand_has_low,
            "buttons": [b["name"] for b in buttons],
            "btn_low_conf": btn_has_low,
        })

        print(f"[{i}/{count}] 已儲存：{filename} (手牌 {len(hand_cards)} 張 | 按鈕 {len(buttons)} 個)")

        elapsed = time.perf_counter() - loop_t0
        if elapsed < interval:
            time.sleep(interval - elapsed)

    _, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem_peak_mb = mem_peak / (1024 * 1024)

    meta_path = os.path.join(save_dir, "stream_log.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    captured_frames = sum(1 for r in records if r["captured"])

    print("\n" + "=" * 64)
    print("📊 [W11 Day 3] 連抓掉幀、分區低信心與記憶體峰值報告")
    print("=" * 64)
    print(f"📌 總幀數 / 成功擷取幀數   | {captured_frames} / {count} 幀")
    print(f"📌 異常漏抓間隔 (> {interval*1.5:.2f}s) | {len(drop_intervals)} 次 {drop_intervals if drop_intervals else '(無漏抓)'}")
    print(f"📌 手牌區低信心 / 可判讀   | {hand_low_conf_frames} / {hand_readable_frames} 幀")
    print(f"📌 按鈕區低信心 / 可判讀   | {btn_low_conf_frames} / {btn_readable_frames} 幀")
    print(f"📌 連抓程序記憶體峰值      | {mem_peak_mb:.2f} MB")
    print(f"📁 影格與逐幀日誌已存至    | {meta_path}")
    print("=" * 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="W11 Day 3 連續抓幀與低信心監控")
    parser.add_argument("--save-dir", type=str, default="data/raw/w11_day3_stream", help="輸出資料夾")
    parser.add_argument("--count", type=int, default=30, help="連拍張數")
    parser.add_argument("--interval", type=float, default=0.5, help="抓圖間隔秒數")
    parser.add_argument("--monitor", type=int, default=1, help="螢幕編號")
    parser.add_argument("--offline-sim", action="store_true", help="無真人桌時使用既有關鍵幀測流程")
    args = parser.parse_args()

    record_frames(
        save_dir=args.save_dir,
        count=args.count,
        interval=args.interval,
        monitor_number=args.monitor,
        offline_sim=args.offline_sim,
    )