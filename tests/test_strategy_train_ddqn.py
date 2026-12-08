import math
from dataclasses import replace

import pytest
import torch

from src.strategy.action_mask import ACTION_SPACE_SIZE, action_to_index
from src.strategy.baseline import RandomPolicy
from src.strategy.evaluation_plan import EvaluationGame
from src.strategy.self_play import record_transitions
from src.strategy.train_ddqn import ddqn_targets, make_q_networks, train_batch


# 把實際裝置放進測試名稱，PyCharm 的測試樹也會顯示。
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_ID = (
    f"cuda:{torch.cuda.current_device()} {torch.cuda.get_device_name(DEVICE)}"
    if DEVICE.type == "cuda" else "cpu"
)


@pytest.fixture(scope="module", params=[DEVICE], ids=[DEVICE_ID])
def steps():
    # 牌山 87 有胡牌與放槍，可核對正負終局獎勵。
    policies = [RandomPolicy(seed=20 + seat) for seat in range(4)]
    _, transitions = record_transitions(EvaluationGame(87, 0), policies)
    return transitions


def test_online_selects_legal_action_and_target_scores_it(steps):
    step = next(s for s in steps if len(s.next_legal_actions) >= 2)
    terminal = next(s for s in steps if s.done and s.reward < 0)
    legal = [action_to_index(action) for action in step.next_legal_actions]
    first, second = legal[:2]
    illegal = next(i for i in range(ACTION_SPACE_SIZE) if i not in legal)

    online, target = make_q_networks(DEVICE)
    with torch.no_grad():
        # 非法動作得 100 分，合法動作中以 first 的 -1 分最高。
        online.q_head.weight.zero_()
        online.q_head.bias.fill_(-20)
        online.q_head.bias[first] = -1
        online.q_head.bias[second] = -2
        online.q_head.bias[illegal] = 100

        # 目標網路偏好 second，但必須讀取 first 的 6 分。
        target.q_head.weight.zero_()
        target.q_head.bias.zero_()
        target.q_head.bias[first] = 6
        target.q_head.bias[second] = 40
        target.q_head.bias[illegal] = 80

    # 終局放在第一列，折扣後的估值只加回第二列。
    actual = ddqn_targets(online, target, [terminal, step], gamma=0.5)
    expected = torch.tensor(
        [float(terminal.reward), step.reward + 0.5 * 6], device=DEVICE,
    )
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad


def test_terminal_targets_equal_each_seats_reward(steps):
    online, target = make_q_networks(DEVICE)
    terminal = [step for step in steps if step.done]

    assert len(terminal) == 4
    expected = torch.tensor(
        [step.reward for step in terminal], dtype=torch.float32, device=DEVICE,
    )
    torch.testing.assert_close(ddqn_targets(online, target, terminal), expected)


def test_nonterminal_step_requires_legal_actions(steps):
    online, target = make_q_networks(DEVICE)
    step = next(s for s in steps if not s.done)

    # 非終局若缺少下一手合法選項，應直接報錯。
    with pytest.raises(ValueError, match="no legal next action"):
        ddqn_targets(online, target, [replace(step, next_legal_actions=())])


def test_batch_updates_online_weights_only(steps):
    online, target = make_q_networks(DEVICE)
    before = [p.detach().clone() for p in online.parameters()]
    optimizer = torch.optim.Adam(online.parameters(), lr=0.001)

    # 用有輸贏的終局樣本，確認一次更新只改到線上網路。
    batch = [step for step in steps if step.done and step.reward != 0]
    assert batch
    loss = train_batch(online, target, optimizer, batch)

    assert math.isfinite(loss)
    assert any(not torch.equal(p, old) for p, old in zip(online.parameters(), before))
    assert all(torch.equal(p, old) for p, old in zip(target.parameters(), before))