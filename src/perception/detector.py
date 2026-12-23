import cv2
import numpy as np
import os
import time
from src.perception.loader import TemplateLoader
from src.perception.verifier import MultiFrameVerifier
from src.perception.utils import match_templates_in_crop, calculate_dynamic_scale, nms_1d_x, ordered_matches

class MahjongDetector:
    # 外部管理生命週期，預設維持單執行緒比對。
    template_executor = None

    def __init__(self, template_dir="data/samples", threshold=0.60):
        self.default_threshold = threshold
        self.loader = TemplateLoader(template_dir)
        self.templates = self.loader.load()
        self.verifier = MultiFrameVerifier(history_size=3, match_threshold=2)

        # ⚡ 效能核心：灰階與多尺度縮放快取
        self.cached_scale = None
        self.small_templates_gray = {}
        self.enlarged_btn_templates = {}
        self.enlarged_btn_gray = {}
        self.base_height = 1980.0
        self.base_scale = 0.4
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _small_gray(self, template, scale):
        """縮小模板並轉成比對使用的灰階影像（同步套用 CLAHE 保持特徵域一致）。"""
        resized = cv2.resize(template, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        return self.clahe.apply(gray)

    def _update_template_cache(self, current_scale):
        if self.cached_scale != current_scale:
            self.small_templates_gray = {
                name: self._small_gray(
                    template,
                    self.base_scale if name.startswith("btn_") else current_scale
                )
                for name, template in self.templates.items()
            }
            self.enlarged_btn_templates = {}
            self.enlarged_btn_gray = {}
            for name, mult in [("btn_pass", 1.10), ("btn_chi", 1.15), ("btn_gang", 1.10)]:
                tpl = self.templates.get(name)
                if tpl is not None:
                    large = cv2.resize(tpl, (0, 0), fx=mult, fy=mult, interpolation=cv2.INTER_LINEAR)
                    self.enlarged_btn_templates[name] = large
                    self.enlarged_btn_gray[name] = self._small_gray(large, self.base_scale)
            self.cached_scale = current_scale

    def _refine_large_pass(self, crop, roi, response, scale):
        """縮圖取樣偏移時，只在最強候選附近以原解析度複核放大取消鈕。"""
        _, peak, _, (px, py) = cv2.minMaxLoc(response)
        if peak < 0.40:  # 僅用於定位，不能當成可點擊的信心分數。
            return None
        h, w = self.enlarged_btn_templates["btn_pass"].shape[:2]
        x, y = round(px / scale), round(py / scale)
        radius = int(np.ceil(1 / scale))
        left, top = max(0, x - radius), max(0, y - radius)
        patch = crop[top:y + h + radius, left:x + w + radius]
        if patch.shape[0] < h or patch.shape[1] < w:
            return None

        # 指定整數輸出尺寸，避免 fx/fy 在高度取整時使用不同的取樣位置。
        template = cv2.resize(self.templates["btn_pass"], (w, h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        target = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template
        if not np.ptp(target):  # 常數模板的正規化相關係數沒有判別力。
            return None
        scores = cv2.matchTemplate(gray, target, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, (dx, dy) = cv2.minMaxLoc(scores)
        if confidence < 0.90:
            return None
        return {"name": "btn_pass", "confidence": confidence,
                "bbox": (roi["left"] + left + dx, roi["top"] + top + dy, w, h)}

    def _match_buttons_direct(self, small_crop_gray, roi, tpl_gray_dict, tpl_orig_dict, keys,
                              threshold, current_scale, *, pass_crop=None, parallel=True):
        """直接對單次縮放的按鈕區域執行模板匹配，避免二次縮放造成特徵模糊。"""
        x, y = roi['left'], roi['top']

        def match_button(name):
            """單一按鈕保留原本的大圖複核條件。"""
            matches = []
            tpl_g = tpl_gray_dict.get(name)
            if tpl_g is None:
                return matches
            t_h, t_w = tpl_g.shape[:2]
            if small_crop_gray.shape[0] < t_h or small_crop_gray.shape[1] < t_w:
                return matches

            res = cv2.matchTemplate(small_crop_gray, tpl_g, cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= threshold)
            if name == "btn_pass" and pass_crop is not None and not loc[0].size:
                refined = self._refine_large_pass(pass_crop, roi, res, current_scale)
                if refined is not None:
                    matches.append(refined)
            orig_h, orig_w = tpl_orig_dict[name].shape[:2]
            for pt in zip(*loc[::-1]):
                matches.append({
                    'name': name,
                    'bbox': (
                        int(pt[0] / current_scale) + x,
                        int(pt[1] / current_scale) + y,
                        orig_w,
                        orig_h,
                    ),
                    'confidence': float(res[pt[1], pt[0]]),
                })
            return matches

        raw_results = ordered_matches(match_button, keys, self.template_executor if parallel else None)
        return nms_1d_x(raw_results, overlap_thresh=0.35)

    def _recheck_peng(self, buttons, gray, roi, height, scale):
        """原圖槓模板可能命中較小的碰鈕，只在槓框內複核同位置的碰。"""
        peng = self.templates.get("btn_peng")
        if peng is None or height >= self.base_height or not any(b["name"] == "btn_gang" for b in buttons):
            return
        ratio = height / self.base_height
        size = (round(peng.shape[1] * ratio), round(peng.shape[0] * ratio))
        if min(size) * scale < 1:
            return
        resized = cv2.resize(peng, size, interpolation=cv2.INTER_AREA)
        small = self._small_gray(resized, scale)
        for i, button in enumerate(buttons):
            if button["name"] != "btn_gang" or button.get("low_confidence") or "enabled" in button:
                continue
            x, y, w, h = button["bbox"]
            left = round((x - roi["left"]) * scale)
            top = round((y - roi["top"]) * scale)
            patch = gray[top:top + round(h * scale), left:left + round(w * scale)]
            # 沿用按鈕強匹配與類別分差要求，不從匹配結果推斷槓鈕可用。
            hits = self._match_buttons_direct(
                patch, {"left": x, "top": y}, {"btn_peng": small}, {"btn_peng": resized},
                ["btn_peng"], max(0.75, button["confidence"] + 0.03), scale,
            )
            if len(hits) == 1:
                hits[0]["margin"] = round(hits[0]["confidence"] - button["confidence"], 3)
                buttons[i] = hits[0]

    @staticmethod
    def _smooth_background(crop):
        """合併通道計算整張圖的標準差，避免大型 float64 暫存陣列。"""
        if crop.dtype == np.uint8 and crop.ndim in (2, 3):
            # 先展平每列的通道，不能平均三個通道的標準差。臨界值沿用原判斷。
            deviation = cv2.meanStdDev(crop.reshape(crop.shape[0], -1))[1].item()
            if abs(deviation - 15.) > 1e-7:
                return deviation < 15.
        return float(np.std(crop)) < 15.

    def _detect_buttons(self, image, roi, button_keys, current_scale):
        """比對原始與放大按鈕模板（單次精準縮放，先過濾無按鈕的純平滑牌桌背景）。"""
        crop = image[roi['top']:roi['top'] + roi['height'], roi['left']:roi['left'] + roi['width']]
        if crop.size == 0 or self._smooth_background(crop):
            return []

        small_crop = cv2.resize(crop, (0, 0), fx=current_scale, fy=current_scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_crop, cv2.COLOR_BGR2GRAY) if small_crop.ndim == 3 else small_crop
        small_crop_gray = self.clahe.apply(gray)

        buttons = self._match_buttons_direct(
            small_crop_gray, roi, self.small_templates_gray, self.templates, button_keys, 0.72, current_scale
        )
        if "btn_peng" in button_keys:
            self._recheck_peng(buttons, small_crop_gray, roi, image.shape[0], current_scale)
        matched = {b["name"] for b in buttons if b["confidence"] >= 0.75}

        pending = [(name, threshold) for name, threshold in (
            ("btn_pass", 0.75), ("btn_chi", 0.7765), ("btn_gang", 0.85)
        ) if name not in matched and name in self.enlarged_btn_templates]

        def match_large(item):
            """放大模板各自讀取同一張灰階圖，避免在工作執行緒內再提交任務。"""
            name, threshold = item
            larger = self._match_buttons_direct(
                small_crop_gray, roi, self.enlarged_btn_gray, self.enlarged_btn_templates,
                [name], threshold, current_scale, pass_crop=crop if name == "btn_pass" else None,
                parallel=False,
            )
            return name, larger

        # 比對可同時執行，碰槓排除及 NMS 必須依原順序逐一合併。
        pool = self.template_executor
        batches = pool.map(match_large, pending) if pool and len(pending) > 1 else map(match_large, pending)
        for name, larger in batches:
            if name == "btn_gang":
                # 不讓放大槓模板覆蓋同位置已辨識的碰鈕。
                larger = [hit for hit in larger if not any(
                    b["name"] == "btn_peng" and abs(hit["bbox"][0] - b["bbox"][0]) < b["bbox"][2] / 2
                    for b in buttons
                )]
            if larger:
                buttons = nms_1d_x([b for b in buttons if b["name"] != name] + larger)

        return buttons

    @staticmethod
    def control_roi(image, kind):
        """讓完整偵測和重拍比對共用相同的像素邊界與取整方式。"""
        top, left, width, height = {
            "animation": (.30, .25, .50, .40),
            "buttons": (.45, .40, .55, .45),
            "arrow": (.60, .42, .16, .12),
            "settlement": (.85, .02, .96, .15),
        }[kind]
        h, w = image.shape[:2]
        return dict(top=int(h * top), left=int(w * left), width=int(w * width), height=int(h * height))

    def detect_animation(self, image, anim_keys, threshold=0.70, current_scale=0.4):
        if not anim_keys:
            return False, []
        center_roi = self.control_roi(image, "animation")
        anims = match_templates_in_crop(image, center_roi, self.small_templates_gray, self.templates, anim_keys, threshold, current_scale, executor=self.template_executor)
        return len(anims) > 0, [a['name'] for a in anims]

    @staticmethod
    def _has_turn_arrow(crop, *, min_value=155):
        """以中央向下收窄的亮藍箭頭區分我方回合與出牌特效外框。"""
        if not crop.size:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (90, 140, min_value), (130, 255, 255))
        height, width = mask.shape
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
            # 箭頭會上下浮動，以相對尺寸和水平位置篩選，不固定垂直座標。
            if not (abs(x + w / 2 - width / 2) <= .08 * width
                    and .11 * width <= w <= .30 * width and .15 * height <= h <= .43 * height
                    and .35 <= area / (w * h) <= .78):
                continue
            component = labels[y:y+h, x:x+w] == label
            band = max(1, h // 3)
            if np.count_nonzero(component[:band]) > 1.5 * np.count_nonzero(component[-band:]):
                return True
        return False

    def detect_turn_and_settlement(self, image, current_scale=0.4, *, kong_prompt=False):
        indicator_roi = self.control_roi(image, "arrow")
        crop_indicator = image[indicator_roi['top']:indicator_roi['top']+indicator_roi['height'], indicator_roi['left']:indicator_roi['left']+indicator_roi['width']]

        # 槓提示的半透明底條可能遮暗箭頭；仍須符合原有的顏色、位置和形狀。
        is_my_turn = self._has_turn_arrow(crop_indicator, min_value=50 if kong_prompt else 155)

        bottom_roi = self.control_roi(image, "settlement")
        btn_keys = [k for k in self.templates.keys() if 'ready' in k or 'leave' in k]
        settlement_btns = match_templates_in_crop(image, bottom_roi, self.small_templates_gray, self.templates, btn_keys, self.default_threshold, current_scale)

        return is_my_turn, len(settlement_btns) > 0

    def prepare_controls(self, image):
        """依輸入尺寸準備模板，回傳本幀比例。"""
        current_scale = calculate_dynamic_scale(image.shape[0], self.base_scale, self.base_height)
        self._update_template_cache(current_scale)
        return current_scale

    def detect_control_animation(self, image, current_scale):
        """以完整偵測相同的模板和門檻辨識動畫。"""
        anim_keys = [k for k in self.templates if k.startswith('anim_')]
        return self.detect_animation(image, anim_keys, threshold=0.70, current_scale=current_scale)

    def detect_control_buttons(self, image, current_scale):
        """辨識操作按鈕，保留原本多尺度比對。"""
        button_keys = [k for k in self.templates if k.startswith('btn_')]
        return self._detect_buttons(image, self.control_roi(image, "buttons"), button_keys, current_scale)

    def detect_native_buttons(self, image):
        """原尺寸只補查按鈕。所有 btn_ 模板使用固定 base_scale，沿用已準備的模板。"""
        if self.cached_scale is None:
            self.prepare_controls(image)
        scale = self.base_scale * (self.base_height / image.shape[0])
        return self.detect_control_buttons(image, scale)

    def detect_controls(self, image):
        """辨識回合、動畫、結算及按鈕，供重拍確認沿用同一組模板。"""
        current_scale = self.prepare_controls(image)
        is_animating, active_animations = self.detect_control_animation(image, current_scale)
        buttons = self.detect_native_buttons(image)
        kong_prompt = any(b["name"] == "btn_gang" and b["confidence"] >= 0.85
                          and not b.get("low_confidence") for b in buttons)
        is_my_turn, in_settlement = self.detect_turn_and_settlement(
            image, current_scale=current_scale, kong_prompt=kong_prompt,
        )
        return {
            'is_animating': is_animating,
            'active_animations': active_animations,
            'is_my_turn': is_my_turn,
            'in_settlement': in_settlement,
            'action_buttons': buttons,
        }

    def detect_full_state(self, image, scan_secondary_rois=False):
        """完整辨識保留花牌與原有的次要區域選項。"""
        return self._detect_state(image, scan_secondary_rois, scan_flowers=True)

    def detect_discard_state(self, image):
        """出牌確認只要求暗牌、控制區與驗證，未掃描的花牌不回報為零張。"""
        return self._detect_state(image, False, scan_flowers=False)

    def _detect_state(self, image, scan_secondary_rois, *, scan_flowers):
        """兩種入口共用原始辨識順序，每張新幀只更新一次多幀驗證。"""
        start_time = time.time()
        if image is None:
            return {}

        img_h, img_w = image.shape[:2]

        current_scale = calculate_dynamic_scale(img_h, self.base_scale, self.base_height)
        controls = self.detect_controls(image)

        ROI = {
            'hand': {'top': int(img_h * 0.68), 'left': 0, 'width': img_w, 'height': int(img_h * 0.32)},
            'flower': {'top': int(img_h * 0.45), 'left': 0, 'width': img_w, 'height': int(img_h * 0.55)},
            'river': {'top': int(img_h * 0.20), 'left': int(img_w * 0.20), 'width': int(img_w * 0.60), 'height': int(img_h * 0.45)},
            'melds': {'top': int(img_h * 0.65), 'left': int(img_w * 0.78), 'width': int(img_w * 0.22), 'height': int(img_h * 0.20)}
        }

        normal_card_keys = [k for k in self.templates.keys() if k.isdigit() and int(k) < 34]
        hand_cards = match_templates_in_crop(image, ROI['hand'], self.small_templates_gray, self.templates, normal_card_keys, self.default_threshold, current_scale, executor=self.template_executor)
        if scan_flowers:
            flower_card_keys = [k for k in self.templates.keys() if (k.isdigit() and 34 <= int(k) < 42) or str(k).startswith(('34', '35', '36', '37', '38', '39', '40', '41'))]
            flower_cards = match_templates_in_crop(image, ROI['flower'], self.small_templates_gray, self.templates, flower_card_keys, self.default_threshold, current_scale, executor=self.template_executor)

        verification = self.verifier.update(hand_cards)
        validity = self.verifier.validate_state(hand_cards, in_settlement=controls['in_settlement'])

        river_cards, melds = [], []
        if scan_secondary_rois:
            river_cards = match_templates_in_crop(image, ROI['river'], self.small_templates_gray, self.templates, normal_card_keys, self.default_threshold, current_scale, executor=self.template_executor)
            melds = match_templates_in_crop(image, ROI['melds'], self.small_templates_gray, self.templates, normal_card_keys, self.default_threshold, current_scale, executor=self.template_executor)

        cost_time = (time.time() - start_time) * 1000
        return {
            'hand_cards': hand_cards,
            **({'flower_cards': flower_cards} if scan_flowers else {}),
            'river_cards': river_cards,
            'melds': melds,
            **controls,
            'verification': verification,
            'validity': validity,
            'performance': {'cost_time_ms': round(cost_time, 2), 'fps': round(1000.0 / cost_time if cost_time > 0 else 0, 1)}
        }

if __name__ == "__main__":
    detector = MahjongDetector(template_dir="data/samples", threshold=0.60)
    raw_dir = os.path.join("data", "raw")

    test_img_path = None
    if os.path.exists(raw_dir):
        for f in sorted(os.listdir(raw_dir)):
            if f.startswith("test_") and f.lower().endswith(('.png', '.jpg', '.jpeg')):
                if "test_05" in f:
                    test_img_path = os.path.join(raw_dir, f)
                    break
                elif test_img_path is None:
                    test_img_path = os.path.join(raw_dir, f)

    if test_img_path and os.path.exists(test_img_path):
        print(f"正在執行純程式碼優化測試: {test_img_path}")
        image = cv2.imread(test_img_path)
        full_state = detector.detect_full_state(image)
        print(f"手牌 ({len(full_state['hand_cards'])} 張): {[i['name'] for i in full_state['hand_cards']]}")
        print(f"花牌 ({len(full_state['flower_cards'])} 張): {[i['name'] for i in full_state['flower_cards']]}")
        print(f"單幀耗時: {full_state['performance']['cost_time_ms']} ms ({full_state['performance']['fps']} FPS)")
    else:
        print("[Error] 找不到可用的測試圖片！")