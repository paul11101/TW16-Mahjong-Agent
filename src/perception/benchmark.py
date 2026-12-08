import glob
import time
import tracemalloc
import cv2
import numpy as np
from src.perception.detector import MahjongDetector
from src.perception.adapter import format_state_for_agent

def run_stability_benchmark(loops=25):
    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)
    frames = sorted(glob.glob("data/raw/game_stream_02/*.png"))
    cached_images = [cv2.imread(f) for f in frames]

    # 在圖片與模板皆載入完畢後才啟動記憶體追蹤，精準測量「連續推論迴圈」是否有記憶體洩漏
    tracemalloc.start()
    mem_start, _ = tracemalloc.get_traced_memory()

    total_frames = len(cached_images) * loops
    latencies_ms = []
    low_conf_events = 0
    min_score_seen = 1.0

    print(f"⏱️ [W11 穩定性基準測試] 載入 {len(cached_images)} 幀，連續循環 {loops} 輪（共 {total_frames} 幀）...\n")

    for _ in range(loops):
        for img in cached_images:
            t0 = time.perf_counter()
            raw_state = detector.detect_full_state(img)
            state = format_state_for_agent(raw_state)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            for card in raw_state.get("hand_cards", []):
                # 相容 score / confidence / max_val 等常見鍵名
                score = card.get("score", card.get("confidence", card.get("val", 1.0)))
                if score < min_score_seen:
                    min_score_seen = score
                if card.get("low_confidence", False):
                    low_conf_events += 1

    mem_current, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_ms = np.mean(latencies_ms)
    p95_ms = np.percentile(latencies_ms, 95)
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0
    mem_delta_mb = (mem_current - mem_start) / (1024 * 1024)
    mem_peak_mb = mem_peak / (1024 * 1024)

    print(f"📌 平均單幀推論延遲   | {avg_ms:6.2f} ms (P95: {p95_ms:6.2f} ms)")
    print(f"📌 視覺處理吞吐量     | {fps:6.1f} FPS")
    print(f"📌 連續推論記憶體增量 | {mem_delta_mb:+6.2f} MB (迴圈峰值波動: {mem_peak_mb:5.2f} MB)")
    print(f"📌 低信心警告觸發數   | {low_conf_events} 次 / {total_frames} 幀 (歷史最低置信度: {min_score_seen:.3f})")

if __name__ == "__main__":
    run_stability_benchmark(loops=25)