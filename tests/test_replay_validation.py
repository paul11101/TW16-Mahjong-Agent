import pytest

from scripts.generate_batch_data import iter_game_records
from src.rules.opponent_pool import OpponentPool
from src.strategy.replay_validation import (
    ReplayValidationError,
    replay_simulation_game,
    validate_human_event_log,
)


def test_seeded_replay_rejects_discard_of_tile_not_in_hand_with_location():
    records = list(
        iter_game_records(
            1,
            20261208,
            opponent_pool=OpponentPool({"balanced": 1}),
        )
    )
    first = records[0]
    assert first["action"]["action"] == "discard"
    seat = first["observation"]["seat"]
    missing_tile = next(
        tile
        for tile in range(34)
        if tile not in first["observation"]["hand"]
    )
    assert missing_tile not in first["observation"]["hand"]
    first["action"]["tile"] = missing_tile

    with pytest.raises(ReplayValidationError) as error:
        replay_simulation_game(records)

    message = str(error.value)
    assert "第 1 局" in message
    assert first["game_id"] in message
    assert f"座位 {seat}" in message
    assert "步數 0" in message
    assert "不在該座位此步的合法動作清單中" in message


def test_seeded_replay_accepts_unchanged_generated_game():
    records = iter_game_records(
        1,
        20261208,
        opponent_pool=OpponentPool({"balanced": 1}),
    )

    result = replay_simulation_game(records)

    assert set(result.scores_dict) == {0, 1, 2, 3}


def test_human_event_log_checks_visible_options_and_settlement_screen():
    option = {
        "action_id": "discard_0",
        "action_type": "discard",
        "tile_ids": [0],
        "target_tile_id": None,
        "parameters": {},
        "reason": None,
    }
    events = [
        {
            "event_id": "legal-1",
            "game_id": "human-game",
            "event_type": "legal_actions_generated",
            "payload": {"actions": [option]},
        },
        {
            "event_id": "decision-1",
            "game_id": "human-game",
            "event_type": "decision_made",
            "payload": {
                "legal_actions_event_id": "legal-1",
                "selected_action": option,
            },
            "metadata": {"seat": 0},
        },
        {
            "event_id": "finished",
            "game_id": "human-game",
            "event_type": "game_finished",
            "payload": {
                "settlement_screen": {
                    "final_scores": {
                        "0": 20000,
                        "1": 20000,
                        "2": 20000,
                        "3": 20000,
                    }
                }
            },
        },
    ]

    assert validate_human_event_log(events) is None

    with pytest.raises(ReplayValidationError, match="settlement_screen"):
        validate_human_event_log(events[:-1])

    events[1]["payload"]["selected_action"] = {
        **option,
        "tile_ids": [33],
    }
    with pytest.raises(ReplayValidationError, match="可見選項"):
        validate_human_event_log(events)
