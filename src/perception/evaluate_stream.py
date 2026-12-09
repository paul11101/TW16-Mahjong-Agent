import argparse
import json
import os
import tracemalloc
import cv2
from src.perception.detector import MahjongDetector
from src.perception.adapter import format_state_for_agent

DEFAULT_STREAM_DIR = "data/raw/w11_day3_stream"
DEFAULT_GT_PATH = "data/ground_truth/w11_eval_gt.json"


def evaluate_recorded_stream(stream_dir=DEFAULT_STREAM_DIR, gt_path=DEFAULT_GT_PATH):
    """
    W11 Day 4：逐幀重播 Day 3 錄影片段（讀取 stream_log.json 與實體影像），
    比對人工標記並結合 adapter 狀態檢查，將失敗自動分類為：
    1. 抓不到畫面 (capture_failed)
    2. 辨錯牌 (wrong_card)
    3. 信心不足 (low_confidence)
    同時列出漏讀幀數、可回到原圖的失敗路徑與重播記憶體峰值。
    """
    log_path = os.path.join(stream_dir, "stream_log.json")
    if not os.path.exists(log_path):
        print(f"❌ 找不到串流日誌 {log_path}，請先執行：python -m src.perception.record_stream --offline-sim")
        return

    with open(log_path, "r", encoding="utf-8") as f:
        stream_records = json.load(f)

    gt_records = {}
    if os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            gt_records = json.load(f)

    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)
    tracemalloc.start()

    failures = []
    missed_frames = 0
    wrong_card_frames = 0
    low_conf_frames = 0
    stable_count = 0
    valid_count = 0

    print("=" * 68)
    print("🎞️ [W11 Day 4] 連抓片段逐幀重播與失敗原因歸因分析")
    print("=" * 68)

    for rec in stream_records:
        step = rec["step"]
        fname = rec["file"]
        img_path = os.path.join(stream_dir, fname)

        # 原因 1：抓不到畫面（日誌標記未擷取或原圖檔案遺失）
        if not rec.get("captured", False) or not os.path.exists(img_path):
            missed_frames += 1
            failures.append({
                "step": step,
                "file": img_path,
                "reason": "抓不到畫面 (capture_failed)",
                "detail": "影格擷取失敗或檔案遺失",
            })
            continue

        img = cv2.imread(img_path)
        if img is None:
            missed_frames += 1
            failures.append({
                "step": step,
                "file": img_path,
                "reason": "抓不到畫面 (corrupt_image)",
                "detail": "影像毀損無法解碼",
            })
            continue

        raw_state = detector.detect_full_state(img)
        agent_json = format_state_for_agent(raw_state)

        if agent_json["status"]["is_stable"]:
            stable_count += 1
        if agent_json["validity"]["is_valid"]:
            valid_count += 1

        pred_cards = [c["name"] for c in raw_state.get("hand_cards", [])]
        has_low_conf = any(c.get("low_confidence", False) for c in raw_state.get("hand_cards", [])) or any(
            b.get("low_confidence", False) for b in raw_state.get("buttons", [])
        )

        # 比對人工標準答案
        gt = gt_records.get(fname)
        is_wrong = False
        detail_msg = ""
        if gt is not None:
            gt_cards = gt["hand_cards"]
            if pred_cards != gt_cards:
                is_wrong = True
                detail_msg = f"人工答案 {gt_cards} vs 系統預測 {pred_cards}"

        # 原因 2：辨錯牌（優先歸因）
        if is_wrong:
            wrong_card_frames += 1
            failures.append({
                "step": step,
                "file": img_path,
                "reason": "辨錯牌 (wrong_card)",
                "detail": detail_msg,
            })
        # 原因 3：信心不足
        elif has_low_conf:
            low_conf_frames += 1
            failures.append({
                "step": step,
                "file": img_path,
                "reason": "信心不足 (low_confidence)",
                "detail": "部分手牌或按鈕置信度低於門檻",
            })

    _, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem_peak_mb = mem_peak / (1024 * 1024)

    report_path = os.path.join(stream_dir, "replay_failure_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)

    total = len(stream_records)
    print(f"📌 總重播幀數           | {total} 幀 (穩定幀: {stable_count}/{total} | 合法幀: {valid_count}/{total})")
    print(f"📌 1. 抓不到畫面 (漏讀) | {missed_frames} 幀")
    print(f"📌 2. 辨錯牌            | {wrong_card_frames} 幀")
    print(f"📌 3. 信心不足          | {low_conf_frames} 幀")
    print(f"📌 重播程序記憶體峰值   | {mem_peak_mb:.2f} MB")
    print("-" * 68)

    if failures:
        print("🚨 失敗步追蹤清單（可直接開啟原圖路徑）：")
        for item in failures[:5]:
            print(f"   • Step {item['step']:02d} | {item['reason']} | 原圖: {item['file']}")
            print(f"     └─ {item['detail']}")
    else:
        print("✅ 全數影格通過重播比對，三類失敗皆為 0 幀！")

    print(f"\n📁 完整失敗歸因報告已存至：{report_path}")
    print("=" * 68)


def evaluate_game_stream(stream_dir="data/raw/game_stream_01"):
    """保留原本的連續影格穩定率與合法率測試"""
    print("=" * 60)
    print(f"🎬 執行動態對局影格串流測試: {stream_dir}")
    print("=" * 60)

    if not os.path.exists(stream_dir):
        print(f"[Notice] 尚未找到資料夾: {stream_dir}")
        return

    img_files = sorted([f for f in os.listdir(stream_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    if not img_files:
        print(f"[Notice] {stream_dir} 資料夾內目前尚無影格圖片。")
        return

    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)
    total_frames = len(img_files)
    valid_count = 0
    stable_count = 0
    total_time_ms = 0.0

    for idx, fname in enumerate(img_files, 1):
        fpath = os.path.join(stream_dir, fname)
        img = cv2.imread(fpath)
        raw_state = detector.detect_full_state(img)
        agent_json = format_state_for_agent(raw_state)

        cost_ms = raw_state["performance"]["cost_time_ms"]
        total_time_ms += cost_ms
        is_stable = agent_json["status"]["is_stable"]
        is_valid = agent_json["validity"]["is_valid"]

        if is_stable:
            stable_count += 1
        if is_valid:
            valid_count += 1

        print(f"影格 [{idx}/{total_frames}] {fname} | 耗時: {cost_ms:.1f}ms | 穩定: {is_stable} | 合法: {is_valid}")

    avg_latency = total_time_ms / total_frames if total_frames > 0 else 0
    print("=" * 60)
    print("📊 連續影格評測總結:")
    print(f"  * 總分析影格數: {total_frames}")
    print(f"  * 平均單幀延遲: {avg_latency:.2f} ms ({1000/avg_latency:.1f} FPS)")
    print(f"  * 影格穩定率: {stable_count / total_frames * 100:.1f}% ({stable_count}/{total_frames})")
    print(f"  * 狀態合法率: {valid_count / total_frames * 100:.1f}% ({valid_count}/{total_frames})")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="W11 Day 4 連續影格串流重播與失敗歸因")
    parser.add_argument("--stream-dir", type=str, default=DEFAULT_STREAM_DIR, help="錄影資料夾路徑")
    parser.add_argument("--gt-path", type=str, default=DEFAULT_GT_PATH, help="人工標準答案 JSON 路徑")
    parser.add_argument("--legacy", action="store_true", help="執行舊版 game_stream_01 穩定率測試")
    args = parser.parse_args()

    if args.legacy:
        evaluate_game_stream()
    else:
        evaluate_recorded_stream(stream_dir=args.stream_dir, gt_path=args.gt_path)