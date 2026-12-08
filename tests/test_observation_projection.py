"""驗證網頁與純截圖入口交給策略的公開觀測資料。"""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.common.logger import AppLogger
from src.control.capture import ScreenCapture
from src.control.game_profile import state_from_visible_hand
from src.strategy.adapters import game_state_to_observation
from src.strategy.baseline import BaselinePolicy
from test_interface import run_real_game, run_real_loop
from test_interface.fakes import FakeMouse
from test_interface.live_common import LiveSession
from test_interface.table_view import build_table_view
from test_interface.web_observer import state_from_view
from tests.test_real_loop import setup_loop
from tests.test_vision_melds import SINGLE_CHI, reaction_state
from tests.test_vision_turns import OVER, REGION, S16, S17, SeqDetector, build


class RecordingPolicy(BaselinePolicy):
    """記下策略實際收到的觀測，再交給既有出牌策略。"""

    def __init__(self):
        super().__init__()
        self.observations = []

    def decide(self, observation, legal_actions):
        self.observations.append(observation)
        return super().decide(observation, legal_actions)


@pytest.mark.parametrize("round_wind", range(4))
def test_web_view_preserves_round_wind_and_wall_count(round_wind):
    dealer, seat = 3, 1
    state = state_from_visible_hand("web", [0, 1, 2], seat=seat, dealer=dealer, wall_count=0)
    state.round_wind = round_wind
    view = build_table_view(state, seat)

    observation = game_state_to_observation(state_from_view("web", view, seat), seat)

    assert observation.round_wind == round_wind
    assert observation.seat_wind == 2
    assert observation.remaining_tiles == 0


def test_legacy_web_view_without_round_wind_keeps_default():
    state = state_from_visible_hand("web", [0, 1, 2], wall_count=42)
    view = build_table_view(state, 0)
    del view["round_wind"]

    observation = game_state_to_observation(state_from_view("web", view), 0)

    assert observation.round_wind == 0
    assert observation.remaining_tiles == 42


def test_vision_loop_preserves_unknown_wall_count(tmp_path):
    policy = RecordingPolicy()
    with AppLogger(log_dir=str(tmp_path), game_id="g") as logger:
        runner, mouse, _, _ = build([S17, S17, S16, OVER], policy=policy, logger=logger)
        summary = runner.run()

    assert summary.finished and summary.completed == 1
    assert len(mouse.clicks) == 1
    assert [obs.remaining_tiles for obs in policy.observations] == [None]
    events = [json.loads(line) for line in (tmp_path / "g.jsonl").read_text(encoding="utf-8").splitlines()]
    state_event = next(event for event in events if event["event_type"] == "state_updated")
    assert state_event["payload"]["wall_count"] is None
    assert state_event["payload"]["seat_wind"] is None
    assert state_event["payload"]["round_wind"] is None


@pytest.mark.parametrize("click", [False, True])
@pytest.mark.parametrize("wind_args, expected_winds", [
    ([], (None, None)),
    (["--dealer", "1", "--round-wind", "0"], (3, 0)),
    (["--dealer", "0"], (0, None)),
    (["--round-wind", "2"], (None, 2)),
])
def test_real_game_projects_desktop_winds(monkeypatch, tmp_path, click, wind_args, expected_winds):
    from src.perception import detector

    policy = RecordingPolicy()
    mouse = FakeMouse()
    frame = np.zeros((REGION.height, REGION.width, 3), dtype=np.uint8)
    locator = SimpleNamespace(find=lambda: REGION, is_foreground=lambda: True)
    session = LiveSession(locator, ScreenCapture(region=REGION, grab_fn=lambda _: frame), REGION, frame)
    monkeypatch.setattr(run_real_game, "WindowLocator", lambda _: locator)
    monkeypatch.setattr(run_real_game, "open_session", lambda _: session)
    monkeypatch.setattr(run_real_game, "_make_policy", lambda _: policy)
    monkeypatch.setattr(run_real_game, "_save_diagnostics", lambda *args: None)
    monkeypatch.setattr(run_real_game, "make_mouse", lambda **kwargs: mouse)
    monkeypatch.setattr(detector, "MahjongDetector", lambda **kwargs: SeqDetector([S17]))
    args = ["run_real_game", "--log-dir", str(tmp_path), "--no-verify"]
    monkeypatch.setattr(sys, "argv", args + wind_args + (["--click"] if click else []))

    assert run_real_game.main() == 0
    assert len(mouse.clicks) == int(click)
    (observation,) = policy.observations
    assert observation.remaining_tiles is None
    assert (observation.seat_wind, observation.round_wind) == expected_winds

def test_real_loop_passes_wind_options_to_strategy(monkeypatch, tmp_path):
    """連續版命令列的風位應傳入出牌的策略觀測。"""
    policy = RecordingPolicy()
    points = setup_loop(
        monkeypatch, tmp_path, [S17], "--max-steps", "1", "--no-verify",
        "--dealer", "2", "--round-wind", "1",
    )
    monkeypatch.setattr(run_real_loop, "ActionPolicy", lambda **_: policy)

    run_real_loop.main()

    assert len(points) == 2
    (observation,) = policy.observations
    assert (observation.seat_wind, observation.round_wind) == (2, 1)
    assert observation.remaining_tiles is None
    (log_path,) = tmp_path.glob("*.jsonl")
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    payload = next(event["payload"] for event in events if event["event_type"] == "state_updated")
    assert (payload["seat_wind"], payload["round_wind"]) == (2, 1)


def test_vision_reaction_passes_desktop_winds_to_strategy():
    """吃碰的策略觀測也要沿用同一局的風位。"""
    from src.control.game_profile import DesktopWinds

    before = reaction_state(SINGLE_CHI, 5, 3, "btn_chi")
    policy = RecordingPolicy()
    runner, _, _, _ = build(
        [before, before, OVER], policy=policy, own_melds=[], confirm=False,
        desktop_winds=DesktopWinds(dealer=3, round_wind=2),
    )

    runner.run()

    (observation,) = policy.observations
    assert (observation.seat_wind, observation.round_wind) == (1, 2)
    assert observation.remaining_tiles is None
