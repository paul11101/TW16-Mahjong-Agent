"""W13 離線比對存檔畫面，不連線、不擷取桌面、不點擊。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from src.control.vision_adapter import DetectorVision
from src.perception.detector import MahjongDetector


def main():
    """兩個獨立辨識器依相同順序看圖，交錯先後，計時不含讀檔與模型初始化。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, choices=(2, 4, 6, 8), default=4)
    parser.add_argument("--melds", action="store_true", help="同步掃描河牌和副露")
    args = parser.parse_args()
    visions = [DetectorVision(MahjongDetector(), scan_reaction_target=True) for _ in range(2)]
    if not all(v.detector.templates for v in visions):
        parser.error("請從專案根目錄執行並確認 data/samples 有模板")
    times = [[], []]
    with ThreadPoolExecutor(args.workers) as pool:
        visions[1].detector.template_executor = pool
        for i, path in enumerate(args.frames + args.frames[::-1]):
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                parser.error(f"無法解碼 {path.name}")
            states = []
            for j in (i % 2, 1 - i % 2):
                start = perf_counter()
                state = visions[j].detect(frame, scan_melds=args.melds)
                times[j].append((perf_counter() - start) * 1000)
                states.append({k: v for k, v in state.items() if k != "performance"})
            if states[0] != states[1]:
                raise ValueError(f"辨識不一致，畫面 {i + 1} {path.name}")
            print(f"{i + 1}  serial={times[0][-1]:.1f} ms  parallel={times[1][-1]:.1f} ms")
    for workers, samples in zip((1, args.workers), times):
        p95 = sorted(samples)[ceil(.95 * len(samples)) - 1]
        print(f"workers={workers} n={len(samples)} median={median(samples):.1f} ms p95={p95:.1f} ms")
    print("辨識一致（排除 performance 欄位）")


if __name__ == "__main__":
    main()

