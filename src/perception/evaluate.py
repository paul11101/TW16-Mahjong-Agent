import argparse
import glob
import json
import os
import time
import cv2
from src.perception.detector import MahjongDetector

GT_PATH = "data/ground_truth/w11_eval_gt.json"
STREAM_DIR = "data/raw/game_stream_02"


def generate_initial_ground_truth(detector):
    """生成 W11 初始人工標準答案基準檔草稿"""
    os.makedirs(os.path.dirname(GT_PATH), exist_ok=True)
    frames = sorted(glob.glob(os.path.join(STREAM_DIR, "*.png")))
    gt_records = {}

    for path in frames:
        fname = os.path.basename(path)
        img = cv2.imread(path)
        if img is None:
            continue
        state = detector.detect_full_state(img, scan_secondary_rois=False)
        gt_records[fname] = {
            "hand_cards": [c["name"] for c in state.get("hand_cards", [])],
            "buttons": [b["name"] for b in state.get("buttons", [])],
            "is_my_turn": bool(state.get("is_my_turn", False)),
        }

    with open(GT_PATH, "w", encoding="utf-8") as f:
        json.dump(gt_records, f, ensure_ascii=False, indent=2)
    print(f"✅ 已生成初始標準答案檔：{GT_PATH}（共 {len(gt_records)} 幀，請人工核對確認）")


def run_gt_evaluation(detector, inject_error=False):
    """W11 Day 1 & Day 5：對照人工標準答案 JSON，輸出每張預測牌、預測按鈕、錯圖路徑與可重跑基準報告"""
    if not os.path.exists(GT_PATH):
        print(f"❌ 找不到 {GT_PATH}，請先執行：python -m src.perception.evaluate --init-gt")
        return

    with open(GT_PATH, "r", encoding="utf-8") as f:
        gt_records = json.load(f)

    if inject_error and gt_records:
        first_file = sorted(gt_records.keys())[0]
        if gt_records[first_file]["hand_cards"]:
            orig = gt_records[first_file]["hand_cards"][0]
            fake = "9w" if orig != "9w" else "1w"
            gt_records[first_file]["hand_cards"][0] = fake
            print(f"🧪 [W11 驗收測試] 已故意將 {first_file} 第 1 張答案從 '{orig}' 篡改為 '{fake}'\n")

    total = len(gt_records)
    exact_match = 0
    first_error_reported = False
    per_frame_results = []
    error_image_paths = []

    print("=" * 64)
    print("🎯 開始執行 W11 視覺辨識可重跑基準評測 (Reproducible Benchmark)")
    print("=" * 64)

    for fname in sorted(gt_records.keys()):
        img_path = os.path.join(STREAM_DIR, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ 載入失敗：{fname}")
            continue

        state = detector.detect_full_state(img, scan_secondary_rois=False)
        pred_cards = [c["name"] for c in state.get("hand_cards", [])]
        pred_buttons = sorted([b["name"] for b in state.get("buttons", [])])
        pred_turn = bool(state.get("is_my_turn", False))

        gt = gt_records[fname]
        gt_cards = gt["hand_cards"]
        gt_buttons = sorted(gt["buttons"])
        gt_turn = bool(gt["is_my_turn"])

        is_match = (pred_cards == gt_cards and pred_buttons == gt_buttons and pred_turn == gt_turn)
        if is_match:
            exact_match += 1
        else:
            error_image_paths.append(img_path)
            if not first_error_reported:
                first_error_reported = True
                print(f"🚨 發現第一個辨識不一致！檔案：{fname}")
                if pred_cards != gt_cards:
                    max_len = max(len(pred_cards), len(gt_cards))
                    for idx in range(max_len):
                        p_val = pred_cards[idx] if idx < len(pred_cards) else "<缺牌>"
                        g_val = gt_cards[idx] if idx < len(gt_cards) else "<多牌>"
                        if p_val != g_val:
                            print(f"   👉 首個錯牌位置：手牌第 {idx + 1} 張 | 人工答案: '{g_val}' vs 系統預測: '{p_val}'")
                            break
                if pred_buttons != gt_buttons:
                    print(f"   👉 按鈕不一致 | 人工答案: {gt_buttons} vs 系統預測: {pred_buttons}")
                if pred_turn != gt_turn:
                    print(f"   👉 輪次判斷不一致 | 人工答案: {gt_turn} vs 系統預測: {pred_turn}")

        per_frame_results.append({
            "file": fname,
            "image_path": img_path,
            "match": is_match,
            "pred_hand_cards": pred_cards,
            "pred_buttons": pred_buttons,
            "pred_is_my_turn": pred_turn,
        })

    pass_rate = (exact_match / total * 100) if total > 0 else 0
    out_report = {
        "benchmark_version": "W11_D5_frozen_v1",
        "exact_match_count": exact_match,
        "total_frames": total,
        "pass_rate_pct": round(pass_rate, 2),
        "error_image_paths": error_image_paths,
        "predictions": per_frame_results,
    }

    report_path = "data/ground_truth/w11_day5_benchmark_output.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(out_report, f, ensure_ascii=False, indent=2)

    print("-" * 64)
    print(f"📊 整手完全命中率：{exact_match}/{total} ({pass_rate:.1f}%)")
    print(f"🖼️ 錯圖路徑清單   ：{error_image_paths if error_image_paths else '[] (無錯圖)'}")
    print(f"📁 可重跑基準輸出 ：{report_path}")
    print("=" * 64)


def run_legacy_benchmark(detector):
    """保留原本 Week 5 Day 5 的 test_*.png 狀態合法性與 FPS 基準評測"""
    raw_dir = os.path.join("data", "raw")
    if not os.path.exists(raw_dir):
        print(f"[Error] 找不到測試目錄: {raw_dir}")
        return

    test_files = sorted([f for f in os.listdir(raw_dir) if f.startswith("test_") and f.endswith(".png")])
    if not test_files:
        print("[Warning] data/raw/ 中沒有找到任何 test_*.png 圖片！")
        return

    print("=" * 60)
    print("🚀 開始執行 Week 5 Day 5 全自動化感知引擎評測 (Benchmark)")
    print("=" * 60)

    total_files = len(test_files)
    valid_count = 0
    total_time_ms = 0.0

    for idx, file_name in enumerate(test_files, 1):
        file_path = os.path.join(raw_dir, file_name)
        image = cv2.imread(file_path)
        if image is None:
            print(f"[{idx}/{total_files}] ❌ 載入失敗: {file_name}")
            continue

        start_t = time.time()
        for _ in range(3):
            state = detector.detect_full_state(image, scan_secondary_rois=False)
        cost_time = (time.time() - start_t) * 1000 / 3.0
        total_time_ms += cost_time

        hand_cnt = len(state["hand_cards"])
        flower_cnt = len(state["flower_cards"])
        is_pass = state["validity"]["is_valid"] or state["in_settlement"] or hand_cnt in (0, 7, 10, 13, 15, 16, 17)

        if is_pass:
            valid_count += 1

        status_str = "✅ PASS" if is_pass else "⚠️ INVALID"
        print(f"[{idx}/{total_files}] 圖片: {file_name} ({image.shape[1]}x{image.shape[0]}) -> {status_str}")
        print(f"  ├─ 手牌張數: {hand_cnt} 張 {[c['name'] for c in state['hand_cards']]}")
        print(f"  ├─ 花牌張數: {flower_cnt} 張 {[c['name'] for c in state['flower_cards']]}")
        print(f"  ├─ 狀態判定: 輪到我={state['is_my_turn']} | 結算中={state['in_settlement']}")
        print(f"  └─ 單幀耗時: {cost_time:.2f} ms ({1000/cost_time:.1f} FPS)")
        print("-" * 60)

    avg_time = total_time_ms / total_files if total_files > 0 else 0
    avg_fps = 1000.0 / avg_time if avg_time > 0 else 0
    pass_rate = (valid_count / total_files) * 100 if total_files > 0 else 0

    print("\n📊 綜合評測報告 (Final Benchmark Report)")
    print(f"• 測試圖片總數: {total_files} 張")
    print(f"• 狀態通過率 (Pass Rate): {pass_rate:.1f}%")
    print(f"• 平均單幀延遲 (Avg Latency): {avg_time:.2f} ms")
    print(f"• 平均感知幀率 (Avg FPS): {avg_fps:.1f} FPS")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="視覺辨識模組評測工具")
    parser.add_argument("--init-gt", action="store_true", help="生成 W11 初始標準答案 JSON 草稿")
    parser.add_argument("--inject-error", action="store_true", help="故意修改一個牌名以驗收錯誤定位功能")
    parser.add_argument("--legacy", action="store_true", help="執行舊版 Week 5 test_*.png 評測")
    args = parser.parse_args()

    det = MahjongDetector(template_dir="data/samples", threshold=0.60)
    if args.init_gt:
        generate_initial_ground_truth(det)
    elif args.legacy:
        run_legacy_benchmark(det)
    else:
        run_gt_evaluation(det, inject_error=args.inject_error)