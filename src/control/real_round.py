"""真人桌資料收集。保留原 trace，只有模型組讀取器接受的完整局才輸出 round。"""
from dataclasses import asdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from src.control.release import sha256_file
from src.control.step_trace import load_trace
from src.control.util import atomic_write_json
from src.rules.rule import RULESET_VERSION


def configure_recording(parser, args):
    """僅在明確啟用時要求模型、桌號、完整動作確認與真人場地。"""
    if not args.record_round:
        if args.table_id is not None:
            parser.error("--table-id 需要 --record-round")
        return
    if not (args.table_id or "").strip():
        parser.error("--record-round 需要非空的 --table-id")
    if args.policy != "model" or args.venue != "real_table" or not args.auto_melds:
        parser.error("--record-round 需要 --policy model --auto-melds 及真人桌場地")
    if args.no_verify or args.no_confirm:
        parser.error("收集真人局必須保留重拍及點擊驗證")
    args.trace = True
    # 在啟動視窗、滑鼠前確認模型組的驗收模組可用。
    try:
        from src.strategy.experience import read_round
    except ImportError as exc:
        parser.error(f"請確認已安裝模型組的 src/strategy/experience.py 及其相依模組：{exc}")


def ask_score():
    """僅由操作者在真實結算畫面確認本局淨分，空白或中斷不發布。"""
    while True:
        try:
            text = input("確認從開局完整記錄至結算後，輸入我方本局實際淨分（可正、負或 0；不確定按 Enter 略過）").strip()
            if not text:
                return None
            if not re.fullmatch(r"[+-]?\d+", text):
                print("請輸入整數，例如 -150、0 或 300。")
                continue
            score = int(text)
            if input(f"確認本局淨分 {score:+d}，且全程無接手？輸入 y 確認，其他鍵保留草稿 ").strip().lower() == "y":
                return score
            return None
        except (EOFError, KeyboardInterrupt):
            return None
        except ValueError:
            print("請輸入有效整數。")


class RoundRecorder:
    """包住同步策略，按實際回傳的 Decision 對齊 trace，而非用推論次數當步號。"""

    def __init__(self, policy, folder, game_id, table_id):
        self.policy = policy
        self.folder = Path(folder)
        self.game_id = game_id
        self.table_id = table_id.strip()
        self.trace = self.folder / f"{game_id}.trace.jsonl"
        self.draft = self.folder / f"{game_id}.round.draft.json"
        self.output = self.folder / f"{game_id}.round.json"
        for path in (self.trace, self.draft, self.output):
            if path.exists():
                raise FileExistsError(f"同局紀錄已存在：{path}")
        self.steps = []
        self.calls = []

    def __getattr__(self, name):
        """沿用模型版本、雜湊與代打統計。"""
        return getattr(self.policy, name)

    def decide(self, observation, legal_actions):
        """保留實際交給模型的公開觀察與候選，不從候選分數反推內容。"""
        actions = tuple(legal_actions)
        decision = self.policy.decide(observation, actions)
        self.calls.append((decision, observation, actions))
        return decision

    def wrap(self, turn):
        """每個 trace 步只記一次。重拍可能再次推論，未成功配對的步保留缺口。"""
        def run(snapshot):
            """以同一個決策物件辨認最後送往執行器的輸入。"""
            self.calls.clear()
            index = len(self.steps)
            self.steps.append(None)
            result = turn(snapshot)
            for decision, observation, actions in self.calls:
                if decision is result.decision:
                    self.steps[index] = dict(step=index, observation=asdict(observation),
                                             legal_actions=[asdict(a) for a in actions])
                    break
            return result

        return run

    def finish(self, summary):
        """先存未結算草稿，再用模型組原始 read_round 驗證兩檔，拒絕時不發布。"""
        from src.strategy.experience import read_round

        draft = dict(game_id=self.game_id, table_id=self.table_id, seat=0,
                     rule_version=RULESET_VERSION, completed=False, score_delta=None, steps=self.steps)
        atomic_write_json(self.draft, draft)
        if not summary.finished or summary.reason != "game_over":
            raise ValueError(f"未完整結算（{summary.reason}）")
        if not self.steps or summary.steps != len(self.steps):
            raise ValueError("沒有出手或紀錄步數不符")
        digest = sha256_file(self.trace)
        header, rows = load_trace(self.trace)
        if (not header or header.get("game_id") != self.game_id or header.get("venue") != "real_table"
                or header.get("strategy_version") != self.strategy_version
                or header.get("checkpoint_sha256") != self.checkpoint_sha256 or len(rows) != len(self.steps)):
            raise ValueError("trace 來源、模型版本、雜湊或步數不符")
        for i, (step, row) in enumerate(zip(self.steps, rows, strict=True)):
            if step is None:
                raise ValueError(f"第 {i} 步無法對應模型輸入，可能是規則直接操作或略過")
            if row.get("note") == "inferred_next_draw":
                raise ValueError(f"第 {i} 步僅由下一輪摸牌推定出牌，本局只保留草稿")
            if (row["fallback"] or row["override"] is not None or row["skipped"]
                    or not row["success"] or not row["state_verified"] or not row["ui_action_executed"]):
                raise ValueError(f"第 {i} 步含代打、改選、略過或未確認操作")
        score = ask_score()
        if score is None:
            raise ValueError("尚未確認實際結算淨分")
        with TemporaryDirectory(dir=self.folder) as tmp:
            staged = Path(tmp) / self.output.name
            atomic_write_json(staged, dict(draft, completed=True, score_delta=score))
            (Path(tmp) / self.trace.name).write_bytes(self.trace.read_bytes())
            if sha256_file(Path(tmp) / self.trace.name) != digest:
                raise ValueError("輸入淨分時 trace 有變動")
            table, transitions = read_round(staged)
            if table != self.table_id or len(transitions) != len(rows) or sha256_file(self.trace) != digest:
                raise ValueError("驗收結果或 trace 不一致")
            if self.output.exists():
                raise FileExistsError(self.output)
            staged.rename(self.output)
        print(f"模型組 read_round 驗收通過，桌號 {table}，共 {len(rows)} 步，淨分 {score:+d}")
        print(f"配對檔案 {self.trace} 及 {self.output}")
