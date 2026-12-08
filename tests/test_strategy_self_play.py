from src.common.schemas import ActionType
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


def test_transitions_link_each_seat_and_pay_final_score_once():
    game = EvaluationGame(wall_seed=87, agent_seat=0)
    expected_result, records = self_play.record_round(game, make_policies())
    result, transitions = self_play.record_transitions(game, make_policies())

    assert result == expected_result
    assert tuple(step.record for step in transitions) == records
    assert any(result.score_delta.values())  # 選有輸贏的牌局，才能驗出漏發獎勵

    for seat in range(4):
        # 依原始出場順序取出該座的決策，逐筆核對下一手
        chain = [step for step in transitions if step.record.observation.seat == seat]
        for step, following in zip(chain, chain[1:]):
            assert not step.done
            assert step.reward == 0
            assert step.next_observation == following.record.observation
            assert step.next_legal_actions == following.record.legal_actions

        last = chain[-1]
        assert last.done
        assert last.reward == result.score_delta[seat]
        assert last.next_observation is None
        assert last.next_legal_actions == ()


def test_pong_links_to_the_callers_discard():
    game = EvaluationGame(wall_seed=17, agent_seat=0)
    _, transitions = self_play.record_transitions(game, make_policies())

    # 座位 1 打出牌 8，原輪到座位 2；座位 0 碰牌後改由自己出牌
    caller_steps = (step for step in transitions if step.record.observation.seat == 0)
    pong = next(
        step for step in caller_steps
        if step.record.decision.action.action == ActionType.PONG
        and step.record.decision.action.tile == 8
    )
    assert pong.record.observation.discards[1][-1] == 8
    assert pong.record.observation.current_player == 2
    assert pong.next_observation is not None
    assert pong.next_observation.seat == 0
    assert (8, 8, 8) in pong.next_observation.melds[0]

    # 跳過其他座位的回應，用碰牌者實際的下一手核對完整選項
    discard = next(caller_steps).record
    assert discard.decision.action.action == ActionType.DISCARD
    assert pong.next_observation == discard.observation
    assert pong.next_legal_actions == discard.legal_actions