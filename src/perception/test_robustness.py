import glob
import cv2
import numpy as np
from src.perception.detector import MahjongDetector
from src.perception.adapter import format_state_for_agent

def adjust_brightness(image, factor):
    """ 模擬螢幕亮度變化 (factor < 1.0 變暗, > 1.0 變亮) """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def resize_window(image, scale):
    """ 模擬不同視窗縮放解析度 """
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=interp)

def occlude_hand_cards(image):
    """ 模擬玩家表情符號或吃碰槓特效蓋住手牌區左側 2 張牌 """
    img = image.copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (int(w * 0.04), int(h * 0.72)), (int(w * 0.22), int(h * 0.96)), (40, 40, 40), -1)
    return img

def occlude_button_edge(image):
    """ 模擬滑鼠游標或光暈特效局部遮擋右側操作按鈕邊緣 (20%) """
    img = image.copy()
    h, w = img.shape[:2]
    cv2.circle(img, (int(w * 0.63), int(h * 0.56)), int(h * 0.03), (255, 255, 255), -1)
    return img

def occlude_center_banner(image):
    """ 模擬畫面中央彈出系統公告或連莊提示橫幅（不應影響底部手牌與右側按鈕） """
    img = image.copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (int(w * 0.25), int(h * 0.35)), (int(w * 0.75), int(h * 0.48)), (20, 20, 20), -1)
    return img

def run_robustness_test():
    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)
    frames = sorted(glob.glob("data/raw/game_stream_02/*.png"))

    env_scenarios = {
        "原始畫面 (100%)": lambda img: img,
        "夜間變暗 (亮度 60%)": lambda img: adjust_brightness(img, 0.60),
        "強光偏亮 (亮度 130%)": lambda img: adjust_brightness(img, 1.30),
        "視窗縮小 (解析度 75%)": lambda img: resize_window(img, 0.75),
        "視窗放大 (解析度 125%)": lambda img: resize_window(img, 1.25),
    }

    print(f"🔍 [W10 Day 1] 環境變因強健性測試（共 {len(frames)} 幀基準圖）...\n")

    baseline_results = []
    for f in frames:
        state = format_state_for_agent(detector.detect_full_state(cv2.imread(f)))
        baseline_results.append((state["tiles"]["hand"], state["actions"], state["validity"]["is_valid"]))

    for name, transform in env_scenarios.items():
        detector.verifier.history.clear()
        match_count = 0
        for idx, f in enumerate(frames):
            img = transform(cv2.imread(f))
            state = format_state_for_agent(detector.detect_full_state(img))
            if (state["tiles"]["hand"], state["actions"]) == baseline_results[idx][:2]:
                match_count += 1
        acc = (match_count / len(frames)) * 100
        print(f"📌 {name:<22} | 一致率: {acc:5.1f}% ({match_count}/{len(frames)})")

    print("\n🛡️ [W10 Day 2] 常見遮擋防護與安全攔截測試...\n")

    # 1. 中央系統公告橫幅遮擋：手牌與按鈕應完全不受影響 (目標 100% 一致)
    detector.verifier.history.clear()
    banner_ok = 0
    for idx, f in enumerate(frames):
        state = format_state_for_agent(detector.detect_full_state(occlude_center_banner(cv2.imread(f))))
        if (state["tiles"]["hand"], state["actions"]) == baseline_results[idx][:2]:
            banner_ok += 1
    print(f"📌 中央系統公告遮擋       | 抗干擾一致率: {(banner_ok/len(frames))*100:5.1f}% ({banner_ok}/{len(frames)})")

    # 2. 按鈕局部游標/特效遮擋：依賴 22% 內縮核心特徵抗遮擋 (目標按鈕仍能命中)
    detector.verifier.history.clear()
    btn_ok = 0
    for idx, f in enumerate(frames):
        state = format_state_for_agent(detector.detect_full_state(occlude_button_edge(cv2.imread(f))))
        if state["actions"] == baseline_results[idx][1]:
            btn_ok += 1
    print(f"📌 按鈕邊緣局部遮擋       | 按鈕命中率:   {(btn_ok/len(frames))*100:5.1f}% ({btn_ok}/{len(frames)})")

    # 3. 手牌嚴重遮擋（特效蓋牌）：針對原本合法的手牌幀，驗證能否觸發張數異常攔截或單幀安全鎖
    valid_indices = [i for i, b in enumerate(baseline_results) if b[2]]
    blocked_count = 0
    for idx in valid_indices:
        detector.verifier.history.clear()
        state = format_state_for_agent(detector.detect_full_state(occlude_hand_cards(cv2.imread(frames[idx]))))
        # 被遮擋導致張數變不合法，或單幀未達穩定鎖定 (can_act == False)，即成功阻止誤動作
        if (not state["validity"]["is_valid"]) or (not state["status"]["can_act"]):
            blocked_count += 1
    print(f"📌 手牌特效嚴重遮擋       | 異常攔截率:   {(blocked_count/len(valid_indices))*100:5.1f}% ({blocked_count}/{len(valid_indices)})")

def run_day3_model_guard_test():
    import os, json
    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)
    frames = sorted(glob.glob("data/raw/game_stream_02/*.png"))

    print("\n🧠 [W10 Day 3] VLOG-BC 模型輸入隔離保護與難例分析...\n")

    # 模擬連續串流中突然插入一張被特效嚴重遮擋的難例幀
    os.makedirs("data/hard_examples", exist_ok=True)
    corrupted_count = 0
    leaked_to_model = 0
    hard_records = []

    for idx, f in enumerate(frames):
        detector.verifier.history.clear()
        # 先餵入 2 幀正常畫面建立穩定狀態
        normal_img = cv2.imread(f)
        detector.detect_full_state(normal_img)
        detector.detect_full_state(normal_img)

        # 第 3 幀突然發生手牌特效嚴重遮擋
        occ_img = occlude_hand_cards(normal_img)
        state = format_state_for_agent(detector.detect_full_state(occ_img))

        corrupted_count += 1
        # 模型安全讀取規則：必須同時滿足 is_valid == True 且 can_act == True 才送入 VLOG-BC
        allow_model_inference = state["validity"]["is_valid"] and state["status"]["can_act"]
        if allow_model_inference:
            leaked_to_model += 1
        else:
            hard_records.append({
                "source_frame": os.path.basename(f),
                "detected_hand_count": len(state["tiles"]["hand"]),
                "is_valid": state["validity"]["is_valid"],
                "can_act": state["status"]["can_act"],
                "block_reasons": state["validity"]["reasons"]
            })

    guard_rate = ((corrupted_count - leaked_to_model) / corrupted_count) * 100
    print(f"📌 突發遮擋干擾測試       | 模型輸入污染率: {(leaked_to_model/corrupted_count)*100:5.1f}% ({leaked_to_model}/{corrupted_count})")
    print(f"📌 雙重安全鎖攔截率       | 有效隔離率:     {guard_rate:5.1f}% ({corrupted_count - leaked_to_model}/{corrupted_count})")

    report_path = os.path.join("data", "hard_examples", "w10_day3_hard_cases.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(hard_records, fp, indent=2, ensure_ascii=False)
    print(f"📁 難例分析紀錄已歸檔至: {report_path} (共 {len(hard_records)} 筆)")


if __name__ == "__main__":
    run_robustness_test()
    run_day3_model_guard_test()