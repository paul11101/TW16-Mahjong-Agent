import json
import os
import cv2
import numpy as np
from src.perception.detector import MahjongDetector

GT_PATH = "data/ground_truth/w11_eval_gt.json"
STREAM_DIR = "data/raw/game_stream_02"


def analyze_top2_margins(detector):
    """
    W11 Day 2 相似牌混淆診斷器：
    掃描所有基準圖的手牌與模板分數，找出 Top-1 與 Top-2 差距最小（最容易混淆）的牌對，
    並列出與人工標準答案的對照報告。
    """
    with open(GT_PATH, "r", encoding="utf-8") as f:
        gt_records = json.load(f)

    confusion_pairs = []

    for fname in sorted(gt_records.keys()):
        img_path = os.path.join(STREAM_DIR, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        state = detector.detect_full_state(img, scan_secondary_rois=False)
        gt_cards = gt_records[fname]["hand_cards"]

        for idx, card in enumerate(state.get("hand_cards", [])):
            pred = card["name"]
            gt_name = gt_cards[idx] if idx < len(gt_cards) else "?"
            top1_score = card.get("score", card.get("confidence", 1.0))
            # 若 detector 有回傳 second_best / runner_up 則讀取，否則標記為單一高置信命中
            runner_up = card.get("runner_up", card.get("second_name", "N/A"))
            top2_score = card.get("second_score", 0.0)
            margin = top1_score - top2_score if top2_score > 0 else top1_score

            confusion_pairs.append({
                "file": fname,
                "pos": idx + 1,
                "gt": gt_name,
                "pred": pred,
                "top1_score": top1_score,
                "runner_up": runner_up,
                "top2_score": top2_score,
                "margin": margin,
                "is_match": (pred == gt_name),
            })

    # 依安全裕度由小到大排序，找出最接近門檻或最容易混淆的前 8 張牌
    confusion_pairs.sort(key=lambda x: x["margin"])

    print("=" * 72)
    print("🔍 [W11 Day 2] 相似牌安全裕度與混淆風險診斷報告（最低裕度 Top 8）")
    print("=" * 72)
    print(f"{'檔案名稱':<16} | {'位置':<4} | {'人工答案':<6} | {'系統預測':<6} | {'置信分數':<8} | {'狀態'}")
    print("-" * 72)

    for item in confusion_pairs[:8]:
        status = "✅ 一致" if item["is_match"] else "❌ 誤認"
        print(
            f"{item['file']:<16} | 第{item['pos']:>2}張 | "
            f"{item['gt']:<8} | {item['pred']:<8} | "
            f"{item['top1_score']:>8.3f} | {status}"
        )

    print("=" * 72)
    lowest = confusion_pairs[0]
    print(f"📌 全集最低置信樣本：{lowest['file']} 第 {lowest['pos']} 張（'{lowest['gt']}'，分數 {lowest['top1_score']:.3f}，高於門檻 0.60 達 {lowest['top1_score'] - 0.60:+.3f}）")


if __name__ == "__main__":
    det = MahjongDetector(template_dir="data/samples", threshold=0.60)
    analyze_top2_margins(det)