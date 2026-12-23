from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from src.rules.game_result import GameResult
from src.rules.rule import RulesetConfig
from .dataset_builder import DecisionRecord
from .evaluation_game import play_round
from .evaluation_plan import EvaluationGame, make_game_state
from .interfaces import Decision, LegalAction, LegalActions, Observation, Strategy


class VersionedStrategy(Strategy, Protocol):
    # 每筆決策都記下策略版本，方便追查來源
    strategy_version: str


class TableRecorder:
    def __init__(
            self,
            policies: Sequence[VersionedStrategy],
            game_id: str,
            wall_seed: int,
            rule_version: str,
    ):
        self.policies = tuple(policies)
        self.game_id = game_id
        self.wall_seed = wall_seed
        self.rule_version = rule_version
        self.records: list[DecisionRecord] = []

    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        # 回應別家的捨牌時，依觀測座位選出回應者的策略
        policy = self.policies[observation.seat]
        actions = tuple(legal_actions)
        decision = policy.decide(observation, actions)

        # 一起保存決策當下的觀測、合法選項與選定動作
        self.records.append(DecisionRecord(
            game_id=self.game_id,
            decision_id=str(len(self.records)),
            observation=observation,
            legal_actions=actions,
            decision=decision,
            strategy_version=policy.strategy_version,
            rule_version=self.rule_version,
            wall_seed=self.wall_seed,
        ))

        return decision


def record_round(
        game: EvaluationGame,
        policies: Sequence[VersionedStrategy],
        config: RulesetConfig | None = None,
) -> tuple[GameResult, tuple[DecisionRecord, ...]]:
    if len(policies) != 4:
        raise ValueError("four seat policies are required")

    config = config or RulesetConfig()
    state = make_game_state(game, config)
    recorder = TableRecorder(policies, state.game_id, game.wall_seed, config.ruleset_version)

    # 四座共用同一個記錄器，出牌與回應依引擎呼叫順序編號
    result = play_round(state, [recorder] * 4, config)

    return result, tuple(recorder.records)


@dataclass(frozen=True)
class SelfPlayTransition:
    record: DecisionRecord
    next_observation: Observation | None
    next_legal_actions: tuple[LegalAction, ...]
    reward: int

    @property
    def done(self) -> bool:
        return self.next_observation is None


def record_transitions(
        game: EvaluationGame,
        policies: Sequence[VersionedStrategy],
        config: RulesetConfig | None = None,
) -> tuple[GameResult, tuple[SelfPlayTransition, ...]]:
    result, records = record_round(game, policies, config)
    return result, tuple(build_transitions(records, result.score_delta))


def build_transitions(records: Sequence[DecisionRecord], score_delta: Mapping[int, int]) -> list[SelfPlayTransition]:
    next_by_seat: dict[int, DecisionRecord] = {}
    transitions: list[SelfPlayTransition] = []

    # 從局末往前找，分座記住各自的下一次決策
    for record in reversed(records):
        seat = record.observation.seat
        following = next_by_seat.get(seat)

        transitions.append(SelfPlayTransition(
            record=record,
            next_observation=following.observation if following is not None else None,
            next_legal_actions=following.legal_actions if following is not None else (),
            # 每座只在自己的最後一筆領到該局分差
            reward=score_delta[seat] if following is None else 0,
        ))
        next_by_seat[seat] = record

    # 還原四座實際做決策的先後順序
    transitions.reverse()

    return transitions
