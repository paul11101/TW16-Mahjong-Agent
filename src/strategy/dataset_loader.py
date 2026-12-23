import json
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.control.util import atomic_write_json
from .convert_batch import ROOT, W11_TEACHER
from .training_sample import TrainingSample
from .validate_dataset import audit_batches, reserved_splits, verified_lines

__all__ = ["DecisionDataset", "ShardDataset", "audit_w13", "reserved_splits", "verified_lines", "W11_TEACHER"]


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


# 單檔與多分檔共用批次讀取，依取樣順序回傳。
class _BatchDataset(Dataset):
    def _location(self, index: int) -> tuple[Path, int, int]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> dict:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        rows, streams = [], {}
        with ExitStack() as stack:
            for index in indices:
                path, offset, line_no = self._location(index)
                if path not in streams:
                    streams[path] = stack.enter_context(path.open("rb"))
                stream = streams[path]
                stream.seek(offset)
                try:
                    rows.append(_decode_sample(stream.readline()))
                except ValueError as error:
                    raise ValueError(f"{path}:line {line_no}: {error}") from error
        return rows


class DecisionDataset(_BatchDataset):
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.offsets: list[int] = []
        offset = 0
        with self.path.open("rb") as stream:
            for line in stream:
                self.offsets.append(offset)
                offset += len(line)
        if not self.offsets:
            raise ValueError("dataset is empty")

    def __len__(self) -> int:
        return len(self.offsets)

    def _location(self, index: int) -> tuple[Path, int, int]:
        return self.path, self.offsets[index], index % len(self) + 1


class ShardDataset(_BatchDataset):
    def __init__(self, locations: list[tuple[Path, int, int]]):
        self.locations = locations

    def __len__(self) -> int:
        return len(self.locations)

    def _location(self, index: int) -> tuple[Path, int, int]:
        return self.locations[index]


# 保留原有的 PyCharm 執行入口與匯入路徑。
TARGET = 10_000_000


def audit_w13(root: Path = ROOT) -> dict:
    return audit_batches(root, target=TARGET)


if __name__ == "__main__":
    result = audit_w13()
    for key, part in result["splits"].items():
        ratios = " ".join(f"{k} {v:.2%}" for k, v in part["ratio"].items())
        print(f"{key}｜{part['games']:,} 局｜{part['records']:,} 筆｜{ratios}")
    print(f"可開訓：{result['ready']}｜距離千萬還差 {result['missing']:,} 筆")
    output = ROOT / "reports" / f"w13_inventory_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    print("報告", atomic_write_json(output, result))
