import pytest

from src.common.schemas import ActionType
from src.rules.game_state import GameState, PlayerState
from src.rules.rule import Action, RulesetConfig


def make_players():
    return {seat: PlayerState(seat_id=seat) for seat in range(4)}


def test_wall_at_reserved_eight_stacks_causes_draw_and_dealer_retention():
    state = GameState(
        game_id="w5-reserved-wall-test",
        dealer=2,
        lian_zhuang=1,
        players=make_players(),
        wall=[8] * 16,
    )

    assert state.draw_tile() is None

    assert state.wall_count == len(state.wall) == 16
    assert state.is_over
    assert state.current_turn == 0
    assert state.result == "draw"
    assert state.dealer == 2
    assert state.lian_zhuang == 2


def test_last_drawable_tile_precedes_wall_exhaustion_draw():
    state = GameState(
        game_id="w5-last-drawable-test",
        dealer=1,
        lian_zhuang=3,
        players=make_players(),
        wall=[8] * 17,
    )
    config = RulesetConfig()

    action = state.draw_tile(config=config)

    assert action == Action(action_type=ActionType.DRAW_TILE, tile_id=8)
    assert state.wall_count == len(state.wall) == 16
    assert not state.is_over
    assert state.current_turn == 0
    assert state.result is None
    assert state.lian_zhuang == 3

    state.current_turn = 0
    assert state.draw_tile(config=config) is None
    assert state.is_over
    assert state.current_turn == 0
    assert state.wall_count == len(state.wall) == 16
    assert state.result == "draw"
    assert state.dealer == 1
    assert state.lian_zhuang == 4


def test_draw_after_last_drawable_tile_retains_dealer_and_current_turn():
    state = GameState(
        game_id="w5-last-drawable-settlement-test",
        dealer=2,
        current_turn=3,
        lian_zhuang=4,
        players=make_players(),
        wall=[8] * 17,
    )

    last_drawable_tile = state.draw_tile()

    assert last_drawable_tile == Action(action_type=ActionType.DRAW_TILE, tile_id=8)
    assert state.current_turn == 3
    assert state.wall_count == len(state.wall) == 16
    assert not state.is_over
    assert state.result is None

    no_more_draws = state.draw_tile()

    assert no_more_draws is None
    assert state.is_over
    assert state.wall_count == len(state.wall) == 16
    assert state.result == "draw"
    assert state.dealer == 2
    assert state.lian_zhuang == 5
    assert state.current_turn == 3


@pytest.mark.parametrize(
    ("drawable_tiles", "expected_action", "expected_result"),
    [
        (1, Action(action_type=ActionType.DRAW_TILE, tile_id=21), None),
        (0, None, "draw"),
    ],
    ids=["one-drawable-tile-continues", "reserved-wall-draws"],
)
def test_next_seat_at_drawable_wall_boundary(
    drawable_tiles, expected_action, expected_result,
):
    # 16 張為保留牌；座位 3 棄牌後輪到座位 0。
    players = make_players()
    players[3].hand = [20]
    wall = list(range(16)) + ([21] if drawable_tiles else [])
    state = GameState(
        game_id="w5-next-seat-wall-boundary",
        dealer=2,
        current_turn=3,
        lian_zhuang=1,
        players=players,
        wall=wall,
        wall_count=len(wall),
    )

    state.apply_action(3, Action(action_type=ActionType.DISCARD, tile_id=20))
    assert state.current_turn == 0
    assert state.wall_count == len(state.wall) == 16 + drawable_tiles
    assert state.result is None

    assert state.draw_tile() == expected_action
    assert state.current_turn == 0
    assert state.wall_count == len(state.wall) == 16
    assert state.result == expected_result
    assert state.is_over is (expected_result == "draw")
    assert state.winner_seats == []
    assert state.players[0].hand == ([21] if drawable_tiles else [])
    assert state.dealer == 2
    assert state.lian_zhuang == (2 if expected_result == "draw" else 1)


@pytest.mark.parametrize(
    ("claimant", "hand", "claim", "next_seat"),
    [
        (1, [0, 1, 8], Action(action_type=ActionType.CHI, tile_id=2, sequence=[0, 1, 2]), 2),
        (2, [2, 2, 8], Action(action_type=ActionType.PONG, tile_id=2), 3),
    ],
    ids=["chi", "pong"],
)
def test_claim_at_reserved_wall_discards_before_next_draw(
    claimant, hand, claim, next_seat,
):
    players = make_players()
    players[0].hand = [2]
    players[claimant].hand = hand
    state = GameState(
        game_id="w5-meld-wall-boundary",
        players=players,
        wall=list(range(16)),
        wall_count=16,
    )

    state.apply_action(0, Action(action_type=ActionType.DISCARD, tile_id=2))
    assert state.resolve_reaction_priority({claimant: claim}) == {claimant: claim}
    state.apply_action(claimant, claim)
    assert state.current_turn == claimant
    assert state.wall_count == len(state.wall) == 16
    assert state.result is None

    state.apply_action(claimant, Action(action_type=ActionType.DISCARD, tile_id=8))
    assert state.current_turn == next_seat
    assert state.wall_count == len(state.wall) == 16
    assert state.result is None

    assert state.draw_tile() is None
    assert state.current_turn == next_seat
    assert state.wall_count == len(state.wall) == 16
    assert state.result == "draw"
    assert state.winner_seats == []


@pytest.mark.parametrize(
    ("drawable_tiles", "expected_action", "expected_result"),
    [
        (1, Action(action_type=ActionType.DRAW_TILE, tile_id=21), None),
        (0, None, "draw"),
    ],
    ids=["kong-replacement-continues", "kong-replacement-exhausted"],
)
def test_exposed_kong_replacement_at_wall_boundary(
    drawable_tiles, expected_action, expected_result,
):
    players = make_players()
    players[0].hand = [27]
    players[2].hand = [27, 27, 27, 8]
    wall = list(range(16)) + ([21] if drawable_tiles else [])
    state = GameState(
        game_id="w5-kong-wall-boundary",
        players=players,
        wall=wall,
        wall_count=len(wall),
    )
    state.apply_action(0, Action(action_type=ActionType.DISCARD, tile_id=27))
    kong = Action(action_type=ActionType.KONG, tile_id=27, kong_type="ming")
    assert state.resolve_reaction_priority({2: kong}) == {2: kong}

    assert state.apply_action(2, kong) == expected_action
    assert state.current_turn == 2
    assert state.wall_count == len(state.wall) == 16
    assert state.result == expected_result
    assert state.is_over is (expected_result == "draw")
    assert state.players[2].hand == ([8, 21] if drawable_tiles else [8])
    assert state.players[2].melds[0].tiles == [27, 27, 27, 27]


def test_last_draw_discard_can_win_before_wall_exhaustion():
    players = make_players()
    players[0].hand = [25]
    players[1].hand = [
        0, 1, 2, 3, 4, 5, 9, 10, 11, 18, 19, 20, 27, 27, 27, 31,
    ]
    state = GameState(
        game_id="w5-last-discard-ron",
        players=players,
        wall=list(range(16)) + [31],
        wall_count=17,
    )

    assert state.draw_tile() == Action(action_type=ActionType.DRAW_TILE, tile_id=31)
    state.apply_action(0, Action(action_type=ActionType.DISCARD, tile_id=31))
    assert state.current_turn == 1
    assert state.wall_count == len(state.wall) == 16
    assert state.result is None

    win = Action(action_type=ActionType.WIN, tile_id=31)
    assert win in state.get_reaction_actions(1)
    assert state.resolve_reaction_priority({1: win}) == {1: win}
    state.complete_round(winner_seats=[1])

    assert state.current_turn == 1
    assert state.wall_count == len(state.wall) == 16
    assert state.result == "win"
    assert state.winner_seats == [1]
