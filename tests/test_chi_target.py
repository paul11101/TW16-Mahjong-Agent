"""驗證吃牌目標從規則保留到共通動作、JSONL 與操作回執。"""

import pytest

from src.common.logger import AppLogger
from src.common.schemas import ActionReceipt, Decision, LegalActions
from src.control.button_mapper import ButtonBox, ButtonMapper
from src.control.capture import CaptureRegion
from src.control.controller import AgentController
from src.control.game_profile import state_from_visible_hand
from src.control.pipeline import EventIds, run_reaction_turn
from src.control.replay import check_order, load_events
from src.rules.game_state import LastDiscard
from test_interface.fakes import FakeMouse
from test_interface.scripted_policy import ScriptedPolicy


@pytest.mark.parametrize("target_tile_id", [0, 1, 2])
def test_chi_target_survives_reaction_pipeline(tmp_path, target_tile_id):
    action_id = "chi_0_1_2"
    hand = [tile for tile in range(3) if tile != target_tile_id]
    state = state_from_visible_hand("chi", hand)
    state.last_discard = LastDiscard(player_id=3, tile_id=target_tile_id)
    region = CaptureRegion(10, 20, 400, 200)
    mapper = ButtonMapper(frame_size=(region.width, region.height))
    mapper.update([ButtonBox("chi", 100, 100, 40, 20)])
    mouse = FakeMouse()

    with AppLogger(log_dir=str(tmp_path), game_id=state.game_id) as logger:
        controller = AgentController(game_id=state.game_id, mouse=mouse, logger=logger)
        controller.start()
        try:
            result = run_reaction_turn(
                state, 0, mapper, region, controller,
                game_id=state.game_id, ids=EventIds(), logger=logger,
                policy=ScriptedPolicy(action_id),
            )
        finally:
            controller.stop()

    assert result.success
    assert result.receipt.action.action_id == action_id
    assert result.receipt.action.tile_ids == [0, 1, 2]
    assert result.receipt.action.target_tile_id == target_tile_id
    assert len(mouse.clicks) == 1

    events = load_events(tmp_path / "chi.jsonl")
    assert check_order(events) == []
    payloads = {event["event_type"]: event["payload"] for event in events}
    actions = {action["action_id"]: action for action in payloads["legal_actions_generated"]["actions"]}
    assert actions["pass"]["target_tile_id"] is None
    for action in (
        actions[action_id],
        payloads["decision_made"]["selected_action"],
        payloads["action_completed"]["action"],
    ):
        assert action["action_id"] == action_id
        assert action["tile_ids"] == [0, 1, 2]
        assert action["target_tile_id"] == target_tile_id


def test_legacy_payloads_can_omit_chi_target():
    action = {"action_id": "chi_0_1_2", "action_type": "chi", "tile_ids": [0, 1, 2]}
    legal = LegalActions.model_validate({
        "game_id": "old", "event_id": "legal", "state_event_id": "state", "actions": [action],
    })
    decision = Decision.model_validate({
        "game_id": "old", "event_id": "decision", "decision_id": "d1",
        "legal_actions_event_id": "legal", "selected_action": action,
    })
    receipt = ActionReceipt.model_validate({
        "game_id": "old", "event_id": "completed", "receipt_id": "r1",
        "decision_id": "d1", "action": action,
    })

    for parsed in (legal.actions[0], decision.selected_action, receipt.action):
        assert parsed.tile_ids == [0, 1, 2]
        assert parsed.target_tile_id is None
