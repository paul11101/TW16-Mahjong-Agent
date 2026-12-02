"""Fixed-wall, four-seat-rotation match execution."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol

from src.common.schemas import ActionType
from src.rules.game_result import GameResult, WinType
from src.rules.game_state import GameState, PlayerState, create_shuffled_wall
from src.rules.rule import RulesetConfig
from src.strategy.evaluation_game import play_round
from src.strategy.interfaces import Decision, LegalAction, LegalActions, Observation
from src.strategy.meld_policy import MeldShantenCalculator


class Agent(Protocol):
    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision | LegalAction:
        ...


@dataclass(frozen=True)
class RotatedGameResult:
    wall_seed: int
    target_seat: int
    dealer_seat: int
    game_result: GameResult
    target_tenpai_on_draw: bool | None
    illegal_action_interceptions: tuple[dict[str, object], ...]

    @property
    def target_score_delta(self) -> int:
        return self.game_result.score_delta[self.target_seat]

    def to_dict(self) -> dict[str, object]:
        return {
            "wall_seed": self.wall_seed,
            "target_seat": self.target_seat,
            "dealer_seat": self.dealer_seat,
            "target_score_delta": self.target_score_delta,
            "target_won": self.target_seat in self.game_result.winner_seats,
            "target_self_draw": (
                self.target_seat in self.game_result.winner_seats
                and self.game_result.win_type == WinType.SELF_DRAW
            ),
            "target_deal_in": (
                self.game_result.win_type == WinType.DISCARD_WIN
                and self.game_result.loser_seat == self.target_seat
            ),
            "target_tenpai_on_draw": self.target_tenpai_on_draw,
            "illegal_action_count": len(self.illegal_action_interceptions),
            "illegal_action_interceptions": list(self.illegal_action_interceptions),
            "result": self.game_result.to_dict(),
        }


@dataclass
class _ActionGuard:
    agent: Agent
    seat: int
    intercepted: list[dict[str, object]] = field(default_factory=list)

    def decide(
        self,
        observation: Observation,
        legal_actions: LegalActions,
    ) -> Decision:
        actions = tuple(legal_actions)
        if not actions:
            raise ValueError("legal_actions cannot be empty")

        returned = self.agent.decide(observation, actions)
        if isinstance(returned, Decision):
            decision = returned
            action: object = returned.action
        elif isinstance(returned, LegalAction):
            action = returned
            decision = Decision(returned, 0.0, "agent returned a LegalAction")
        else:
            action = returned
            decision = None

        if decision is not None and action in actions:
            return decision

        self.intercepted.append({
            "seat": self.seat,
            "requested_action": _action_as_dict(action),
            "legal_action_ids": [item.id for item in actions],
        })
        fallback = next(
            (item for item in actions if item.action == ActionType.PASS),
            actions[0],
        )
        return Decision(
            fallback,
            0.0,
            "illegal action intercepted by evaluation arena",
        )


def _action_as_dict(action: object) -> dict[str, object] | str:
    if not isinstance(action, LegalAction):
        return repr(action)
    action_type = (
        action.action.value
        if isinstance(action.action, ActionType)
        else str(action.action)
    )
    return {
        "id": action.id,
        "action": action_type,
        "tile": action.tile,
        "tiles": list(action.tiles),
        "kong_type": action.kong_type,
    }


def _make_initial_state(
    wall_seed: int,
    dealer_seat: int,
    config: RulesetConfig,
    target_seat: int,
) -> GameState:
    state = GameState(
        game_id=f"eval_{wall_seed}_target_{target_seat}",
        dealer=dealer_seat,
        players={seat: PlayerState(seat_id=seat) for seat in range(4)},
        wall=create_shuffled_wall(random.Random(wall_seed)),
    )
    state.deal(config)
    return state


def _target_tenpai(state: GameState, seat: int) -> bool:
    player = state.players[seat]
    return MeldShantenCalculator(len(player.melds)).calculate(
        tuple(player.hand)
    ) == 0


def run_rotated_match(
    target_agent: Agent,
    opponents: tuple[Agent, Agent, Agent] | list[Agent],
    wall_seed: int,
    *,
    config: RulesetConfig | None = None,
    dealer_seat: int = 0,
    max_steps: int = 500,
) -> tuple[RotatedGameResult, RotatedGameResult, RotatedGameResult, RotatedGameResult]:
    """Run four games from one seeded wall with target seated east through north."""
    if type(wall_seed) is not int or wall_seed < 0:
        raise ValueError("wall_seed must be a non-negative integer")
    if len(opponents) != 3:
        raise ValueError("exactly three opponents are required")
    if type(dealer_seat) is not int or dealer_seat not in range(4):
        raise ValueError("dealer_seat must be an integer from 0 to 3")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    config = config or RulesetConfig()
    if config.hand_size != 16 or not config.rule_mechanics.auto_flower_replacement:
        raise ValueError("evaluation requires 16-tile hands and automatic flower replacement")

    results: list[RotatedGameResult] = []
    for target_seat in range(4):
        state = _make_initial_state(
            wall_seed,
            dealer_seat,
            config,
            target_seat,
        )
        seat_agents: list[Agent | None] = [None, None, None, None]
        seat_agents[target_seat] = target_agent
        for offset, opponent in enumerate(opponents, start=1):
            seat = (target_seat + offset) % 4
            seat_agents[seat] = deepcopy(opponent)

        guards = [
            _ActionGuard(agent, seat)
            for seat, agent in enumerate(seat_agents)
            if agent is not None
        ]
        if len(guards) != 4:
            raise RuntimeError("failed to populate all four player seats")

        result = play_round(state, guards, config, max_steps=max_steps)
        if set(result.score_delta) != {0, 1, 2, 3}:
            raise ValueError("game result must contain score changes for all seats")
        if sum(result.score_delta.values()) != 0:
            raise ValueError("four-player score changes must sum to zero")
        tenpai = _target_tenpai(state, target_seat) if result.win_type == WinType.DRAW else None
        illegal_actions = tuple(
            event for guard in guards for event in guard.intercepted
        )
        results.append(
            RotatedGameResult(
                wall_seed=wall_seed,
                target_seat=target_seat,
                dealer_seat=dealer_seat,
                game_result=result,
                target_tenpai_on_draw=tenpai,
                illegal_action_interceptions=illegal_actions,
            )
        )
    return results[0], results[1], results[2], results[3]
