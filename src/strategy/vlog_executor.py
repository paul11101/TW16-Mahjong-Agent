import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .action_mask import ACTION_SPACE_SIZE, CHI_OFFSET
from .encoder import NUM_TILE_TYPES
from .feature_spec import FEATURE_SIZE, feature_slice

class VlogBCExecutor(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_size = FEATURE_SIZE
        # 把決策玩家可見的 555 維特徵編碼成 256 維表示
        self.encoder = nn.Sequential(
            nn.Linear(FEATURE_SIZE, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        # 從牌局表示估計 128 維潛在分布的平均值與對數標準差
        self.prior_mean = nn.Linear(256, 128)
        self.prior_log_std = nn.Linear(256, 128)
        self.action_head = nn.Sequential(
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, ACTION_SPACE_SIZE),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.dim() != 2 or features.size(1) != self.feature_size:
            raise ValueError("expected features or shape [B, 555]")

        if features.dtype != torch.float32:
            raise ValueError("expected float32 features")

        hidden = self.encoder(features)
        latent = self.prior_mean(hidden)

        # 訓練時依分布取樣，評估時直接使用平均值，讓同一牌面得到相同分數
        if self.training:
            log_std = (self.prior_log_std(hidden) - 1.0).clamp(-10.0, 2.0)
            latent = latent + torch.randn_like(latent) * log_std.exp()

        # 輸出 125 個動作的原始分數，合法動作遮罩由呼叫端套用
        return self.action_head(latent)


class DiscardContextExecutor(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = VlogBCExecutor()
        self.discard_count = CHI_OFFSET
        self.tile_types = NUM_TILE_TYPES
        self.visible_stop = feature_slice("melds_3").stop
        # 每種棄牌共用同一個評分器，輸入五個手牌張數與該牌的未見張數上限。
        self.discard_head = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 1))


    def tile_features(self, features: Tensor) -> Tensor:
        batch = features.size(0)
        hand = features[:, :self.discard_count]

        # 萬、筒、條各自補零再取左右兩格，九萬的右邊不會接到一筒。
        suits = hand[:, :27].reshape(batch, 3, 9)
        windows = F.pad(suits, (2, 2)).unfold(2, 5, 1).flatten(1, 2)
        # 字牌只有中央位置放自身張數，四個相鄰位置都補零。
        honors = F.pad(hand[:, 27:].unsqueeze(2), (2, 2))
        nearby = torch.cat((windows, honors), dim=1)

        # 從四張扣掉自己手牌、四家牌河與副露中的已知張數，得到未見張數上限。
        blocks = self.visible_stop // self.tile_types
        seen = features[:, :self.visible_stop].reshape(batch, blocks, self.tile_types)
        unseen = (4.0 - seen.sum(dim=1)[:, :self.discard_count]).clamp(0.0, 4.0)

        return torch.cat((nearby, unseen.unsqueeze(2)), dim=2) / 4.0


    def forward(self, features: Tensor) -> Tensor:
        logits = self.base(features)
        bonus = self.discard_head(self.tile_features(features)).squeeze(2)
        # 只調整前 34 個棄牌分數，吃、碰、槓、胡與過牌沿用主網路的輸出。
        discards = logits[:, :self.discard_count] + bonus

        return torch.cat((discards, logits[:, self.discard_count:]), dim=1)


def build_executor(version: str) -> nn.Module:
    if version == "bc_v1":
        return VlogBCExecutor()

    if version == "bc_v2":
        return DiscardContextExecutor()

    raise ValueError(f"unknown BC model version {version}")