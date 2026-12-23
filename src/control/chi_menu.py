"""多組吃牌選單。只讀取手牌上方的選項，不使用下方工具列或固定選項順序。"""
import cv2
import numpy as np

from src.control.button_mapper import ChoiceBox


def _bands(image):
    """找出三張牌共用的紅色牌背橫條，允許相鄰牌間的小縫。"""
    b, g, r = cv2.split(image)
    mask = ((r > 135) & (g < 52) & (b < 110)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 16), np.uint8))
    return sorted((x, y, w) for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]
                  if 408 <= w <= 440 and 13 <= h <= 29 and area > .77 * w * h)


def _face(crop, templates):
    """比對牌面，要求最佳模板有足夠信心且明顯優於次佳。"""
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (80, 98), interpolation=cv2.INTER_AREA)
    scores = [float(cv2.minMaxLoc(cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED))[1])
              for t in templates]
    best, second = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
    if scores[best] >= .75 and scores[best] - scores[second] >= .07:
        return best
    return None


def menu_choices(frame, templates, target, options):
    """讀取所有順子與染色位置，完整吻合合法選項後才回傳原圖座標。"""
    height, width = frame.shape[:2]
    if (len(options) not in (2, 3) or abs(width / height - 2880 / 1575) > .04
            or frame.ndim != 3 or frame.shape[2] != 3):
        return ()
    top = round(820 * height / 1575)
    bottom = round(1150 * height / 1575)
    image = cv2.resize(frame[top:bottom], (2880, 330))
    bands = _bands(image[:110])
    if len(bands) != len(options) or any(abs(y - 77) > 13 for _, y, _ in bands):
        return ()
    if any(x < 15 or x + w > 2865 for x, _, w in bands):
        return ()
    patterns = [cv2.resize(cv2.cvtColor(templates[str(i)], cv2.COLOR_BGR2GRAY), (69, 87),
                           interpolation=cv2.INTER_AREA) for i in range(34)]
    available = {tuple(sorted(a.tiles)): a.id for a in options}
    choices = []
    for x, y, w in bands:
        tiles = []
        marked = []
        for k in range(3):
            left = round(x + k * w / 3)
            crop = image[y+33:y+229, left-9:left+151]
            if crop.shape[:2] != (196, 160):
                return ()
            tile = _face(crop, patterns)
            if tile is None:
                return ()
            tiles.append(tile)
            # 棄牌底色偏紅，另兩張底色接近白。避開牌背及下方文字。
            pixels = crop[20:172, 16:144].astype(np.int16)
            tint = np.mean((pixels[:, :, 2] - pixels[:, :, 0]) > 48)
            if tint > .48:
                marked.append(tile)
            elif tint > .32:
                return ()
        key = tuple(tiles)
        if marked != [target] or key not in available:
            return ()
        choices.append(ChoiceBox(available.pop(key), round(x * width / 2880),
                                 round((820 + y + 44) * height / 1575),
                                 round(w * width / 2880), round(170 * height / 1575)))
    return tuple(choices) if not available else ()
