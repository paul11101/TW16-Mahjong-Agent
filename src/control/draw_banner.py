"""真人桌流局橫幅。只讀中央畫面，不更新手牌驗證歷史。"""
import cv2


class DrawBanner:
    """以既有模板先篩選縮圖，再以較大影像核對動畫縮放後的字形。"""

    def __init__(self, template, base_height):
        self.height = base_height
        self.samples = []
        gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        for percent in (100, 95, 105, 90, 110):
            self.samples.append((percent, *(
                cv2.resize(gray, None, fx=k * percent / 100, fy=k * percent / 100,
                           interpolation=cv2.INTER_AREA) for k in (.12, .4)
            )))

    @staticmethod
    def _score(image, template):
        """單一比例的最佳相關係數，畫面小於模板時拒絕。"""
        if any(a < b for a, b in zip(image.shape, template.shape)):
            return 0.
        return cv2.minMaxLoc(cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED))[1]

    def match(self, frame):
        """只對初篩命中的比例做第二次確認；回傳比例和分數供日誌核對。"""
        h, w = frame.shape[:2]
        crop = frame[int(h * .30):int(h * .70), int(w * .25):int(w * .75)]
        if not crop.size:
            return None

        def gray(k):
            """按畫面高度縮放同一個中央區域。"""
            scale = k * self.height / h
            image = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        small = gray(.12)
        score, percent, large = max(
            (self._score(small, thumb), percent, large) for percent, thumb, large in self.samples)
        if score < .70:
            return None
        verified = self._score(gray(.4), large)
        if verified >= .80:
            return dict(scale_percent=percent, score=round(verified, 4))
        return None
