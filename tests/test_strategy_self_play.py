from src.strategy import self_play
from src.strategy.baseline import RandomPolicy
from src.strategy.evaluation_game import play_round
from src.strategy.evaluation_plan import EvaluationGame, make_game_state


# 各座使用獨立種子與版本名稱，方便核對決策來源
def make_policies():
    policies = [RandomPolicy(seed=20 + seat) for seat in range(4)]
    for seat, policy in enumerate(policies):
        policy.strategy_version = f"test_seat_{seat}"
    return policies


# 用原引擎的呼叫順序當作核對依據
class ReferencePolicy:
    def __init__(self, seat, policy, calls):
        self.seat = seat
        self.policy = policy
        self.calls = calls

    def decide(self, observation, legal_actions):
        actions = tuple(legal_actions)
        decision = self.policy.decide(observation, actions)
        self.calls.append((self.seat, observation, actions, decision))
        return decision


def test_records_four_seats_in_order_without_changing_the_game():
    game = EvaluationGame(wall_seed=17, agent_seat=0)
    state = make_game_state(game)
    expected_calls = []
    reference_policies = [
        ReferencePolicy(seat, policy, expected_calls)
        for seat, policy in enumerate(make_policies())
    ]

    # 兩局各用一組同種子的策略，避免共用亂數狀態
    expected_result = play_round(state, reference_policies)
    result, records = self_play.record_round(game, make_policies())

    assert result == expected_result
    assert {row.observation.seat for row in records} == {0, 1, 2, 3}
    assert len(records) == len(expected_calls)

    # 逐筆比對座位、牌面、合法選項與決策，連續的過牌也要保留
    for step, (row, expected) in enumerate(zip(records, expected_calls, strict=True)):
        seat, observation, actions, decision = expected
        assert row.game_id == state.game_id
        assert row.wall_seed == game.wall_seed
        assert row.decision_id == str(step)
        assert row.strategy_version == f"test_seat_{seat}"
        assert row.observation.seat == seat
        assert row.observation == observation
        assert row.legal_actions == actions
        assert row.decision == decision
        assert row.decision.action in row.legal_actions


# 交換西、北家的暗手，東、南兩家的首次決策應相同
def test_opening_observations_hide_the_other_two_hands(monkeypatch):
    game = EvaluationGame(wall_seed=17, agent_seat=0)
    initial = make_game_state(game)
    _, original = self_play.record_round(game, make_policies())

    def make_swapped_state(game, config):
        state = make_game_state(game, config)
        west, north = state.players[2], state.players[3]
        west.hand, north.hand = north.hand, west.hand
        return state

    monkeypatch.setattr(self_play, "make_game_state", make_swapped_state)
    _, swapped = self_play.record_round(game, make_policies())

    # 分別比對東家首次出牌與南家首次回應
    for seat in (0, 1):
        before = next(row for row in original if row.observation.seat == seat)
        after = next(row for row in swapped if row.observation.seat == seat)

        assert before.observation.hand == tuple(initial.players[seat].hand)
        assert before.observation == after.observation
        assert before.legal_actions == after.legal_actions
        assert before.decision == after.decision