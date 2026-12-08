from copy import deepcopy
from typing import Sequence

import torch
from torch import Tensor, nn

from .action_mask import ACTION_SPACE_SIZE, build_action_mask
from .encoder import encode_observation
from .feature_spec import FEATURE_SIZE
from .self_play import SelfPlayTransition


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(FEATURE_SIZE, 256), nn.ReLU())
        self.q_head = nn.Linear(256, ACTION_SPACE_SIZE)

    def forward(self, features: Tensor) -> Tensor:
        return self.q_head(self.encoder(features))


def make_q_networks(device: str | torch.device) -> tuple[QNetwork, QNetwork]:
    online = QNetwork().to(device)
    # 目標網路保留獨立的權重副本，更新線上網路時仍可用舊權重估值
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
    # 先填入各座的即時獎勵，只有非終局的列會再加上下一手估值
    targets = torch.tensor([step.reward for step in steps], dtype=torch.float32, device=device,)
    rows, features, masks = [], [], []
    for row, step in enumerate(steps):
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

        # 線上網路選出合法動作，再用這個索引讀取目標網路的 Q 值
        online_q = online(next_features).masked_fill(~legal, -torch.inf)
        actions = online_q.argmax(dim=1, keepdim=True)
        next_q = target(next_features).gather(1, actions).squeeze(1)
        targets[rows] += gamma * next_q

    return targets