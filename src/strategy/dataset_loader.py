import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .training_sample import TrainingSample


# 將單筆訓練樣本轉成 PyTorch 張量
def _decode_sample(line: bytes) -> dict:
    sample = TrainingSample.from_dict(json.loads(line.decode("utf-8")))
    features = torch.tensor(sample.features, dtype=torch.float32)

    # 避免轉成 float32 後發生數值溢位
    if not torch.isfinite(features).all():
        raise ValueError("features exceed float32 range")

    return {
        "game_id": sample.game_id,
        "decision_id": sample.decision_id,
        "features": features,
        "action_mask": torch.tensor(sample.action_mask, dtype=torch.bool),
        "action_index": torch.tensor(sample.action_index, dtype=torch.long),
    }


# 單一 JSONL 資料集
class DecisionDataset(Dataset):
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.offsets: list[int] = []

        # 記錄每筆資料的位元組位置，取樣時才讀取內容
        offset = 0
        with self.path.open("rb") as stream:
            for line in stream:
                self.offsets.append(offset)
                offset += len(line)

        if not self.offsets:
            raise ValueError("dataset is empty")

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, index: int) -> dict:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        rows = []
        with self.path.open("rb") as stream:
            for index in indices:
                stream.seek(self.offsets[index])
                try:
                    rows.append(_decode_sample(stream.readline()))
                except ValueError as error:
                    line = (index if index >= 0 else len(self) + index) + 1
                    raise ValueError(f"line {line}: {error}") from error
        return rows


# 支援跨分檔的訓練資料集
class ShardDataset(Dataset):
    def __init__(self, locations: list[tuple[Path, int, int]]):
        # 位元組偏移從各分檔開頭算起，行號供讀取失敗時定位
        self.locations = locations

    def __len__(self) -> int:
        return len(self.locations)

    def __getitem__(self, index: int) -> dict:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        rows = []

        # 同一批次共用已開啟的分檔，依洗牌順序讀取資料
        with ExitStack() as stack:
            streams = {}
            for index in indices:
                path, offset, line_no = self.locations[index]

                if path not in streams:
                    streams[path] = stack.enter_context(path.open("rb"))

                stream = streams[path]
                stream.seek(offset)

                try:
                    rows.append(_decode_sample(stream.readline()))
                except ValueError as error:
                    raise ValueError(f"{path}:{line_no} {error}") from error

        return rows