import argparse
import json
from pathlib import Path
from random import Random
from tempfile import mkdtemp

import torch
from pydantic import BaseModel

from src.common.schemas import ActionType
from src.control.release import sha256_file
from src.control.step_trace import load_trace
from src.control.util import atomic_write_json
from src.rules.opponent_pool import OpponentPool
from .dataset_builder import DecisionRecord, record_to_sample
from .evaluation_plan import EvaluationGame
from .interfaces import Decision, LegalAction, Observation
from .ruleset_validation import validate_ruleset_version
from .self_play import SelfPlayTransition, record_transitions
from .train_ddqn import DDQNPolicy, make_q_networks, train_batch
from .train_vlog_bc import training_device

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "exports/strategy"
SEED, GAMES, UPDATES = 120_000, 32, 8
BATCH, REAL, SYNC = 64, 8, 4
LR = 0.001


# 真人桌每次決策的牌面與合法動作
class RealStep(BaseModel):
    step: int
    observation: Observation
    legal_actions: tuple[LegalAction, ...]


# 保存真人桌的來源、座位與終局分差
class RealRound(BaseModel):
    game_id: str
    table_id: str
    seat: int
    rule_version: str
    completed: bool
    score_delta: int
    steps: list[RealStep]


def read_round(path: Path):
    # 用局號與步號核對整合端的實際操作
    game = RealRound.model_validate_json(path.read_bytes(), strict=True)
    if not game.completed or not game.steps or not game.table_id.strip():
        raise ValueError("缺少完整牌局或桌號")

    if path.name != f"{game.game_id}.round.json":
        raise ValueError("局號與檔名不符")

    validate_ruleset_version(game.rule_version)

    header, rows = load_trace(path.with_name(f"{game.game_id}.trace.jsonl"))
    if not header or header["venue"] != "real_table" or header["game_id"] != game.game_id:
        raise ValueError("缺少同局真人桌紀錄")

    version = header["strategy_version"]
    if not version.startswith("model_") or len(rows) != len(game.steps):
        raise ValueError("模型來源或步數不符")

    records = []
    for i, (step, row) in enumerate(zip(game.steps, rows, strict=True)):
        if (row["game_id"] != game.game_id or row["venue"] != "real_table"
                or row["step"] != i or step.step != i or step.observation.seat != game.seat):
            raise ValueError(f"第 {i} 步局號、座位或順序不符")

        # 任一步由人改選、代打或未確認執行，整局排除
        if (row["fallback"] is not False or row["override"] is not None
                or row["success"] is not True or row["state_verified"] is not True
                or row["ui_action_executed"] is not True or row["skipped"] is not False):
            raise ValueError(f"第 {i} 步非模型成功出手")

        pick = row["suggestion"]
        actual = row["executed_action_id"]
        actions = {a.id: a for a in step.legal_actions}

        # 棄牌選項必須存在於當下手牌
        if not step.observation.hand or any(
            a.action == ActionType.DISCARD and a.tile not in step.observation.hand
            for a in step.legal_actions
        ):
            raise ValueError(f"第 {i} 步手牌不符")

        if (not pick or not actual or actual not in actions or actual != pick["action_id"]
                or not pick["reason"].startswith(f"model {version.removeprefix('model_')}:")
                or {x["id"] for x in pick["candidates"]} != set(actions)):
            raise ValueError(f"第 {i} 步實選、來源或合法清單不符")

        record = DecisionRecord(
            game.game_id, str(i), step.observation, step.legal_actions,
            Decision(actions[actual], pick["score"], pick["reason"]),
            version, game.rule_version,
        )

        # 沿用既有的牌面、動作索引與遮罩檢查
        record_to_sample(record)
        records.append(record)

    # 真人紀錄只有本座，最後一手才計入該局淨分
    steps = [
        SelfPlayTransition(a, b.observation, b.legal_actions, 0)
        for a, b in zip(records, records[1:])
    ]
    steps.append(SelfPlayTransition(records[-1], None, (), game.score_delta))
    return game.table_id.strip(), steps


def collect_real(folder: Path, train_tables: set[str]):
    real, accepted, held_out, rejected = [], {}, {}, {}
    ids = {p.name.rsplit(".", 2)[0] for p in folder.glob("*")
           if p.name.endswith((".round.json", ".trace.jsonl"))}

    for game_id in sorted(ids):
        path = folder / f"{game_id}.round.json"
        try:
            table, steps = read_round(path)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            rejected[game_id] = str(exc)
            continue

        # 同桌所有牌局只能分到同一側
        if table in train_tables:
            real.extend(steps)
            accepted[game_id] = table
        else:
            held_out[game_id] = table

    return real, {"train": accepted, "held_out": held_out, "rejected": rejected}


def simulate(base):
    # 固定 v0 收集一次經驗，讓兩組共用相同模擬牌局
    pool, steps = OpponentPool(), []

    for i in range(GAMES):
        seed, seat = SEED + i, i // 2 % 4
        player = DDQNPolicy(base, Random(seed))
        policies = [player] * 4

        # 自我對弈與既有對手池交替進行
        if i % 2:
            _, bots = pool.create_policies(seed)
            policies = list(bots)
            policies[seat] = player

        _, rows = record_transitions(EvaluationGame(seed, seat), policies)
        steps.extend(s for s in rows if i % 2 == 0 or s.record.observation.seat == seat)

    return steps


def draw(rows, size, seed):
    if not rows or size < 1:
        raise ValueError("經驗池為空或批次大小無效")

    rng = Random(seed)
    pool, samples = list(rows), []

    # 每輪抽完後重新洗牌
    while len(samples) < size * UPDATES:
        rng.shuffle(pool)

        # 有非零終局分差時，至少保留一筆在首批
        if not samples:
            j = next((i for i, s in enumerate(pool) if s.reward), 0)
            pool[0], pool[j] = pool[j], pool[0]

        samples.extend(pool[:size * UPDATES - len(samples)])

    return [samples[i:i + size] for i in range(0, len(samples), size)]


def make_batches(sim, real):
    if not 0 < REAL < BATCH:
        raise ValueError("真人筆數必須介於 0 和批次大小之間")

    pure = draw(sim, BATCH, SEED)
    groups = {"sim": pure}

    if real:
        # 混合組只替換每批末尾的 8 筆
        extra = draw(real, REAL, SEED + 1)
        groups["mixed"] = [
            a[:-REAL] + b for a, b in zip(pure, extra, strict=True)
        ]

    return groups


def fit(base, batches, device):
    # 每組從相同權重與新的 Adam 狀態開始
    torch.manual_seed(SEED)
    online, target = make_q_networks(device)
    online.load_state_dict(base.state_dict())
    target.load_state_dict(base.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=LR)
    history = []

    for i, batch in enumerate(batches, 1):
        loss = train_batch(online, target, optimizer, batch)

        # 每四次更新同步目標網路
        if i % SYNC == 0:
            target.load_state_dict(online.state_dict())

        history.append({
            "update": i,
            "loss": loss,
            "batch": len(batch),
            "nonzero_rewards": sum(s.reward != 0 for s in batch),
        })

    return {"online": online.state_dict(), "history": history}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path)
    parser.add_argument("--real-dir", type=Path, default=ROOT / "data/strategy/W12/real")
    parser.add_argument("--train-table", action="append", default=[])
    args = parser.parse_args()

    # 自動尋找 W11 已匯出的 DDQN 模型
    path = args.base
    if path is None:
        files = list(EXPORTS.glob("ddqn_v0/*/ddqn_v0.pt"))
        if len(files) != 1:
            parser.error("請用 --base 指定 W11 的 ddqn_v0.pt")
        path = files[0]

    meta = json.loads(path.with_name("training.json").read_text(encoding="utf-8"))
    digest = sha256_file(path)

    if (meta["version"] != "ddqn_v0" or meta["output"] != "raw_q_values"
            or digest != meta["model_sha256"]):
        raise ValueError("W11 模型或雜湊不符")

    device = training_device("cuda")
    gpu = torch.cuda.get_device_name(device)
    print(f"訓練裝置：{device}（{gpu}）", flush=True)

    base = torch.jit.load(str(path), map_location=device).eval()
    real, audit = collect_real(args.real_dir, set(args.train_table))

    print(f"真人訓練 {len(real)} 筆，保留 {len(audit['held_out'])} 局，"
          f"排除 {len(audit['rejected'])} 局")

    if not real:
        print("沒有合格的指定訓練桌，只跑純模擬組。")

    print(f"收集 {GAMES} 局模擬經驗…", flush=True)
    sim = simulate(base)

    # 每次訓練使用獨立目錄，保留原始 v0 權重
    root = EXPORTS / "W12"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="w12_ddqn_", dir=root))

    report = {
        "base_sha256": digest,
        "gpu": gpu,
        "seed": SEED,
        "games": GAMES,
        "batch_size": BATCH,
        "updates": UPDATES,
        "sync_interval": SYNC,
        "sim_available": len(sim),
        "real_available": len(real),
        "lr": LR,
        "tables": audit,
        "groups": {},
    }

    for name, batches in make_batches(sim, real).items():
        saved = fit(base, batches, device)
        output = folder / f"{name}.pt"
        torch.save(saved, output)

        report["groups"][name] = {
            "file": output.name,
            "sha256": sha256_file(output),
            "real_per_batch": REAL if name == "mixed" else 0,
            "history": saved["history"],
        }

        paid = sum(h["nonzero_rewards"] for h in saved["history"])
        print(f"{name} 更新 {len(batches)} 次，非零獎勵 {paid} 筆次：{output}")

    atomic_write_json(folder / "summary.json", report)
    print(f"結果目錄：{folder}")


if __name__ == "__main__":
    main()