from collections import deque, Counter

class MultiFrameVerifier:
    """ 多幀確認器與狀態合理性驗證器 """
    def __init__(self, history_size=3, match_threshold=2):
        self.history_size = history_size
        self.match_threshold = match_threshold
        self.history = deque(maxlen=history_size)

    def update(self, current_hand_cards):
        hand_key = tuple(sorted([card['name'] for card in current_hand_cards]))
        self.history.append(hand_key)

        counts = Counter(self.history)
        most_common_hand, count = counts.most_common(1)[0]
        # 必須歷史累計達標，且「當前最新幀」與穩定結果一致，避免突發遮擋延遲放行
        is_stable = (count >= self.match_threshold) and (hand_key == most_common_hand)

        return {
            'is_stable': is_stable,
            'verified_hand_names': list(most_common_hand),
            'confidence_ratio': round(count / len(self.history), 2)
        }

    def validate_state(self, hand_cards, in_settlement=False):
        if in_settlement:
            return {'is_valid': True, 'need_recap': False, 'reasons': ["In Settlement"]}

        hand_count = len(hand_cards)
        has_low_confidence = any(card.get('low_confidence', False) for card in hand_cards)

        count_valid = hand_count in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17)

        # 檢查相較前一幀是否發生非正常單張出牌的「張數驟降」（如特效遮擋蓋牌）
        sudden_drop = False
        if len(self.history) >= 2:
            prev_count = len(self.history[-2])
            if prev_count > 0 and (prev_count - hand_count) >= 2:
                sudden_drop = True

        need_recap = (not count_valid) or has_low_confidence or sudden_drop

        reasons = []
        if not count_valid:
            reasons.append(f"Invalid hand count: {hand_count}")
        if has_low_confidence:
            reasons.append("Low confidence detected in hand slots")
        if sudden_drop:
            reasons.append(f"Sudden hand count drop: {len(self.history[-2])} -> {hand_count}")

        return {
            'is_valid': count_valid and (not has_low_confidence) and (not sudden_drop),
            'need_recap': need_recap,
            'reasons': reasons if reasons else ["OK"]
        }