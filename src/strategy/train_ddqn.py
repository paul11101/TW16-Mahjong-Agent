from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import mkdtemp
from typing import Sequence

import torch
from torch import Tensor, nn

from src.rules.opponent_pool import OpponentPool
from .action_mask import ACTION_SPACE_SIZE, action_to_index, build_action_mask
from .encoder import encode_observation
from .evaluation_plan import EvaluationGame
from .feature_spec import FEATURE_SIZE
from .interfaces import Decision, LegalActions, Observation
from .self_play import SelfPlayTransition, VersionedStrategy, record_transitions
from .train_vlog_bc import training_device


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(FEATURE_SIZE, 256), nn.ReLU())
        self.q_head = nn.Linear(256, ACTION_SPACE_SIZE)

    def forward(self, features: Tensor) -> Tensor:
        # 每個動作各有一個 Q 值，可表示正或負的預期回報。
        return self.q_head(self.encoder(features))


def make_q_networks(device: str | torch.device) -> tuple[QNetwork, QNetwork]:
    online = QNetwork().to(device)

    # 目標網路從相同權重開始，之後只在同步時更新。
    target = deepcopy(online).requires_grad_(False).eval()
    return online, target


@torch.no_grad()
def ddqn_targets(
    online: QNetwork,
    target: QNetwork,
    steps: Sequence[SelfPlayTransition],
    *,
    gamma: float = 0.99,
) -> Tensor:
    if not steps:
        raise ValueError("steps cannot be empty")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")

    device = next(online.parameters()).device
    targets = torch.tensor(
        [step.reward for step in steps], dtype=torch.float32, device=device,
    )
    rows, features, masks = [], [], []

    for row, step in enumerate(steps):
        # 終局只計該座淨分，其餘紀錄再加上同座下一手的估值。
        if step.next_observation is None:
            continue
        if not step.next_legal_actions:
            raise ValueError("nonterminal step has no legal next action")

        rows.append(row)
        features.append(encode_observation(step.next_observation))
        masks.append(build_action_mask(step.next_legal_actions))

    if rows:
        next_features = torch.tensor(features, dtype=torch.float32, device=device)
        legal = torch.tensor(masks, dtype=torch.bool, device=device)

        # 線上網路選合法動作，目標網路估算該動作的 Q 值。
        online_q = online(next_features).masked_fill(~legal, -torch.inf)
        actions = online_q.argmax(dim=1, keepdim=True)
        next_q = target(next_features).gather(1, actions).squeeze(1)
        targets[rows] += gamma * next_q

    return targets


class DDQNPolicy:
    strategy_version = "ddqn_v0"

    def __init__(self, model: QNetwork, rng: Random, epsilon: float = 0.1):
        self.model = model
        self.device = next(model.parameters()).device
        self.rng = rng
        self.epsilon = epsilon

    @torch.no_grad()
    def decide(self, observation: Observation, legal_actions: LegalActions) -> Decision:
        if not legal_actions:
            raise ValueError("legal_actions cannot be empty")

        features = torch.tensor(
            encode_observation(observation), dtype=torch.float32, device=self.device,
        )
        indices = [action_to_index(action) for action in legal_actions]
        legal_q = self.model(features)[indices]

        # 預設有一成機率探索，其餘選擇 Q 值最高的合法動作。
        if self.rng.random() < self.epsilon:
            pos = self.rng.randrange(len(legal_actions))
        else:
            pos = int(legal_q.argmax().item())

        return Decision(legal_actions[pos], legal_q[pos].item(), self.strategy_version)


def train_batch(
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    steps: Sequence[SelfPlayTransition],
) -> float:
    expected = ddqn_targets(online, target, steps)
    device = expected.device

    features = torch.tensor(
        [encode_observation(step.record.observation) for step in steps],
        dtype=torch.float32, device=device,
    )
    indices = torch.tensor(
        [action_to_index(step.record.decision.action) for step in steps],
        dtype=torch.long, device=device,
    )

    # 只用每筆實選動作的 Q 值計算損失。
    predicted = online(features).gather(1, indices.unsqueeze(1)).squeeze(1)
    loss = nn.functional.smooth_l1_loss(predicted, expected)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("DDQN loss is not finite")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 10.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


# 交替收集自我對弈與對手池經驗，模型更新時機由呼叫端決定。
def collect_episode(
        online: QNetwork, pool: OpponentPool, seed: int, episode: int,
) -> tuple[int, str, tuple[SelfPlayTransition, ...]]:
    seat = (episode // 2) % 4
    learner = DDQNPolicy(online, Random(seed))
    policies: list[VersionedStrategy] = [learner] * 4
    mode = "self_play"

    # 自我對弈與對手池交替進行，對手池的四局各由模型坐不同座位。
    if episode % 2 == 1:
        mode = "opponent_pool"
        _, bots = pool.create_policies(seed)
        policies = list(bots)
        policies[seat] = learner

    _, steps = record_transitions(EvaluationGame(seed, seat), policies)

    # 自我對弈收四座經驗，對手池只收模型座位的經驗。
    if mode == "opponent_pool":
        steps = tuple(step for step in steps if step.record.observation.seat == seat)
    return seat, mode, steps


def main() -> None:
    start_seed = 110_000
    batch_size = 64
    episodes = 8
    sync_interval = 4

    torch.manual_seed(start_seed)
    sampler = Random(start_seed)
    online, target = make_q_networks(training_device("auto"))

    device = next(online.parameters()).device
    label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"DDQN 訓練裝置：{device}（{label}）", flush=True)

    optimizer = torch.optim.Adam(online.parameters(), lr=0.001)
    pool = OpponentPool()
    history = []

    for episode in range(episodes):
        seed = start_seed + episode
        seat, mode, steps = collect_episode(online, pool, seed, episode)
        if not steps:
            raise ValueError(f"牌局 {seed} 沒有模型決策")
        batch = sampler.sample(steps, min(batch_size, len(steps)))
        loss = train_batch(online, target, optimizer, batch)
        update = episode + 1

        if update % sync_interval == 0:
            target.load_state_dict(online.state_dict())

        counts = dict(Counter(step.record.decision.action.action.value for step in batch))
        history.append({
            "update": update,
            "seed": seed,
            "mode": mode,
            "seat": seat,
            "available": len(steps),
            "batch": len(batch),
            "loss": loss,
            "actions": counts,
        })
        print(
            f"更新 {update}/{episodes} | {mode} | 抽樣 {len(batch)}/{len(steps)}"
            f" | loss {loss:.4f} | 動作 {counts}",
            flush=True,
        )

    # 每次執行另存權重與逐步紀錄，供 Day 5 整理曲線。
    root = Path(__file__).resolve().parents[2] / "exports" / "strategy"
    root.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix="ddqn_day4_", dir=root)) / "last.pt"
    torch.save({"online": online.state_dict(), "history": history}, path)
    print(f"訓練結果：{path}")


if __name__ == "__main__":
    main()