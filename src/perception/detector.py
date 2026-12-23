import cv2
import numpy as np
import os
import time
from src.perception.loader import TemplateLoader
from src.perception.verifier import MultiFrameVerifier
from src.perception.utils import match_templates_in_crop, calculate_dynamic_scale, nms_1d_x

class MahjongDetector:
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
            for name, mult in [("btn_pass", 1.10), ("btn_chi", 1.15)]:
                tpl = self.templates.get(name)
                if tpl is not None:
                    large = cv2.resize(tpl, (0, 0), fx=mult, fy=mult, interpolation=cv2.INTER_LINEAR)
                    self.enlarged_btn_templates[name] = large
                    self.enlarged_btn_gray[name] = self._small_gray(large, self.base_scale)
            self.cached_scale = current_scale

    def _match_buttons_direct(self, small_crop_gray, roi, tpl_gray_dict, tpl_orig_dict, keys, threshold, current_scale):
        """直接對單次縮放的按鈕區域執行模板匹配，避免二次縮放造成特徵模糊。"""
        raw_results = []
        x, y = roi['left'], roi['top']
        for name in keys:
            tpl_g = tpl_gray_dict.get(name)
            if tpl_g is None:
                continue
            t_h, t_w = tpl_g.shape[:2]
            if small_crop_gray.shape[0] < t_h or small_crop_gray.shape[1] < t_w:
                continue

            res = cv2.matchTemplate(small_crop_gray, tpl_g, cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= threshold)
            orig_h, orig_w = tpl_orig_dict[name].shape[:2]
            for pt in zip(*loc[::-1]):
                raw_results.append({
                    'name': name,
                    'bbox': (
                        int(pt[0] / current_scale) + x,
                        int(pt[1] / current_scale) + y,
                        orig_w,
                        orig_h,
                    ),
                    'confidence': float(res[pt[1], pt[0]]),
                })
        return nms_1d_x(raw_results, overlap_thresh=0.35)

    def _detect_buttons(self, image, roi, button_keys, current_scale):
        """比對原始與放大按鈕模板（單次精準縮放，先過濾無按鈕的純平滑牌桌背景）。"""
        crop = image[roi['top']:roi['top'] + roi['height'], roi['left']:roi['left'] + roi['width']]
        if crop.size == 0 or float(np.std(crop)) < 15.0:
            return []

        small_crop = cv2.resize(crop, (0, 0), fx=current_scale, fy=current_scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_crop, cv2.COLOR_BGR2GRAY) if small_crop.ndim == 3 else small_crop
        small_crop_gray = self.clahe.apply(gray)

        buttons = self._match_buttons_direct(
            small_crop_gray, roi, self.small_templates_gray, self.templates, button_keys, 0.72, current_scale
        )
        matched = {b["name"] for b in buttons if b["confidence"] >= 0.75}

        for name, thresh in [("btn_pass", 0.75), ("btn_chi", 0.7765)]:
            if name not in matched and name in self.enlarged_btn_templates:
                larger = self._match_buttons_direct(
                    small_crop_gray, roi, self.enlarged_btn_gray, self.enlarged_btn_templates,
                    [name], thresh, current_scale,
                )
                if larger:
                    buttons = nms_1d_x([b for b in buttons if b["name"] != name] + larger)

        return buttons

    def detect_animation(self, image, anim_keys, threshold=0.70, current_scale=0.4):
        if not anim_keys:
            return False, []
        img_h, img_w = image.shape[:2]
        center_roi = {'top': int(img_h * 0.30), 'left': int(img_w * 0.25), 'width': int(img_w * 0.50), 'height': int(img_h * 0.40)}
        anims = match_templates_in_crop(image, center_roi, self.small_templates_gray, self.templates, anim_keys, threshold, current_scale)
        return len(anims) > 0, [a['name'] for a in anims]

    def detect_turn_and_settlement(self, image, current_scale=0.4):
        img_h, img_w = image.shape[:2]
        indicator_roi = {'top': int(img_h * 0.60), 'left': int(img_w * 0.42), 'width': int(img_w * 0.16), 'height': int(img_h * 0.12)}
        crop_indicator = image[indicator_roi['top']:indicator_roi['top']+indicator_roi['height'], indicator_roi['left']:indicator_roi['left']+indicator_roi['width']]

        is_my_turn = False
        if crop_indicator.size > 0:
            hsv = cv2.cvtColor(crop_indicator, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([90, 80, 80]), np.array([130, 255, 255]))
            is_my_turn = cv2.countNonZero(mask) > 150

        bottom_roi = {'top': int(img_h * 0.85), 'left': int(img_w * 0.02), 'width': int(img_w * 0.96), 'height': int(img_h * 0.15)}
        btn_keys = [k for k in self.templates.keys() if 'ready' in k or 'leave' in k]
        settlement_btns = match_templates_in_crop(image, bottom_roi, self.small_templates_gray, self.templates, btn_keys, self.default_threshold, current_scale)

        return is_my_turn, len(settlement_btns) > 0

    def detect_controls(self, image):
        """辨識回合、動畫、結算及按鈕，供重拍確認沿用同一組模板。"""
        img_h, img_w = image.shape[:2]
        current_scale = calculate_dynamic_scale(img_h, self.base_scale, self.base_height)
        self._update_template_cache(current_scale)
        buttons_roi = {'top': int(img_h * 0.45), 'left': int(img_w * 0.40),
                       'width': int(img_w * 0.55), 'height': int(img_h * 0.45)}
        anim_keys = [k for k in self.templates if k.startswith('anim_')]
        button_keys = [k for k in self.templates if k.startswith('btn_')]
        is_animating, active_animations = self.detect_animation(image, anim_keys, threshold=0.70, current_scale=current_scale)
        is_my_turn, in_settlement = self.detect_turn_and_settlement(image, current_scale=current_scale)
        return {
            'is_animating': is_animating,
            'active_animations': active_animations,
            'is_my_turn': is_my_turn,
            'in_settlement': in_settlement,
            'action_buttons': self._detect_buttons(image, buttons_roi, button_keys, self.base_scale * (self.base_height / img_h)),
        }

    def detect_full_state(self, image, scan_secondary_rois=False):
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
        flower_card_keys = [k for k in self.templates.keys() if (k.isdigit() and 34 <= int(k) < 42) or str(k).startswith(('34', '35', '36', '37', '38', '39', '40', '41'))]
        hand_cards = match_templates_in_crop(image, ROI['hand'], self.small_templates_gray, self.templates, normal_card_keys, self.default_threshold, current_scale)
        flower_cards = match_templates_in_crop(image, ROI['flower'], self.small_templates_gray, self.templates, flower_card_keys, self.default_threshold, current_scale)

        verification = self.verifier.update(hand_cards)
        validity = self.verifier.validate_state(hand_cards, in_settlement=controls['in_settlement'])

        river_cards, melds = [], []
        if scan_secondary_rois:
            river_cards = match_templates_in_crop(image, ROI['river'], self.small_templates_gray, self.templates, normal_card_keys, self.default_threshold, current_scale)
            melds = match_templates_in_crop(image, ROI['melds'], self.small_templates_gray, self.templates, normal_card_keys, self.default_threshold, current_scale)

        cost_time = (time.time() - start_time) * 1000
        return {
            'hand_cards': hand_cards,
            'flower_cards': flower_cards,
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