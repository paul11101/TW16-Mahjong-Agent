r"""W11 D1：核對模型端交付的權重（雜湊、輸出格式、合法出牌範例）。

三件事：
1. sha256：與模型端交付的雜湊比對（給前 8 碼以上即可）。
2. 輸出格式：輸入 float32 [1, 555]，輸出 float32 [1, 125] 且全是有限值。
3. 範例：模型端交的「公開觀察＋合法選項＋預期動作」，用 ModelPolicy 重跑，
   動作必須在合法選項內、重複兩次結果相同、等於預期，而且不能是 baseline 代打。

範例檔格式（JSON；cases 也可直接是陣列）：
{"cases": [{"name": "...", "expected_action_id": "discard_27",
            "observation": {hand, discards, melds, flowers, current_player, seat,
                            remaining_tiles, reserved_wall_tiles, round_wind, seat_wind},
            "legal_actions": [{"id": "discard_27", "action": "discard", "tile": 27,
                               "tiles": [], "kong_type": null}, ...]}]}

指令（專案根目錄，PowerShell）：
    python -m src.control.model_verify models\bc_v2.pt --sha256 9eda083d
    python -m src.control.model_verify models\bc_v2.pt --sha256 9eda083d --samples <範例檔>.json --out logs\w11_model_verify.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from src.common.schemas import ActionType
from src.control.model_adapter import ModelPolicy, TorchScriptBackend
from src.control.release import sha256_file
from src.control.util import atomic_write_json
from src.strategy.action_mask import ACTION_SPACE_SIZE
from src.strategy.feature_spec import FEATURE_SIZE
from src.strategy.interfaces import DEFAULT_RESERVED_WALL_TILES, LegalAction, Observation


def sha_matches(actual: str, expected: str) -> bool:
    text = expected.strip().lower()
    if len(text) < 8 or any(c not in "0123456789abcdef" for c in text):
        raise ValueError("預期雜湊至少要 8 碼十六進位")
    return actual.lower().startswith(text)


@dataclass(frozen=True)
class SampleCase:
    name: str
    observation: Observation
    legal_actions: tuple[LegalAction, ...]
    expected_action_id: str


def parse_case(raw: dict[str, Any], index: int = 0) -> SampleCase:
    try:
        o = raw["observation"]
        observation = Observation(
            hand=tuple(o["hand"]),
            discards=tuple(tuple(p) for p in o["discards"]),
            melds=tuple(tuple(tuple(m) for m in p) for p in o["melds"]),
            flowers=tuple(tuple(p) for p in o["flowers"]),
            current_player=o["current_player"],
            seat=o["seat"],
            remaining_tiles=o.get("remaining_tiles"),
            reserved_wall_tiles=o.get("reserved_wall_tiles", DEFAULT_RESERVED_WALL_TILES),
            round_wind=o.get("round_wind", 0),
            seat_wind=o.get("seat_wind", 0),
        )
        actions = tuple(
            LegalAction(
                id=a["id"], action=ActionType(a["action"]), tile=a.get("tile"),
                tiles=tuple(a.get("tiles") or ()), kong_type=a.get("kong_type"),
            )
            for a in raw["legal_actions"]
        )
        expected = raw["expected_action_id"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"範例 #{index} 格式錯誤：{exc!r}") from exc
    if not actions or expected not in {a.id for a in actions}:
        raise ValueError(f"範例 #{index} 的預期動作 {expected!r} 不在合法選項內")
    return SampleCase(str(raw.get("name", f"case_{index}")), observation, actions, expected)


def load_cases(path: str | Path) -> list[SampleCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raws = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(raws, list) or not raws:
        raise ValueError("範例檔必須是非空的 cases 陣列")
    return [parse_case(raw, i) for i, raw in enumerate(raws)]


@dataclass(frozen=True)
class CaseResult:
    name: str
    expected: str
    chosen: str | None
    ok: bool
    note: str


@dataclass(frozen=True)
class VerifyReport:
    path: str | None
    sha256: str | None
    sha_ok: bool | None
    output_ok: bool | None
    output_note: str
    strategy_version: str
    cases: tuple[CaseResult, ...]
    fallbacks: int
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def verify_policy(
    policy: ModelPolicy,
    cases: Sequence[SampleCase] = (),
    *,
    sha256: str | None = None,
    expected_sha: str | None = None,
    path: str | None = None,
    output_check: Callable[[], tuple[bool, str]] | None = None,
) -> VerifyReport:
    problems: list[str] = []

    sha_ok = None
    if expected_sha is not None:
        if sha256 is None:
            sha_ok = False
            problems.append("沒有可比對的 sha256")
        else:
            sha_ok = sha_matches(sha256, expected_sha)
            if not sha_ok:
                problems.append(f"sha256 不符：實際 {sha256[:12]}…，預期 {expected_sha}")

    output_ok, output_note = None, ""
    if output_check is not None:
        try:
            output_ok, output_note = output_check()
        except Exception as exc:  # noqa: BLE001
            output_ok, output_note = False, f"{type(exc).__name__}: {exc}"
        if not output_ok:
            problems.append(f"輸出格式不符：{output_note}")

    results: list[CaseResult] = []
    for case in cases:
        try:
            first = policy.decide(case.observation, case.legal_actions)
            second = policy.decide(case.observation, case.legal_actions)
        except Exception as exc:  # noqa: BLE001
            note = f"{type(exc).__name__}: {exc}"
            results.append(CaseResult(case.name, case.expected_action_id, None, False, note))
            problems.append(f"範例 {case.name} 執行失敗：{note}")
            continue

        notes = []
        if first.action not in case.legal_actions:
            notes.append("動作不在合法選項內")
        if first.action != second.action:
            notes.append("同一輸入兩次結果不同")
        if first.action.id != case.expected_action_id:
            notes.append(f"預期 {case.expected_action_id}，實際 {first.action.id}")
        ok = not notes
        results.append(CaseResult(case.name, case.expected_action_id, first.action.id, ok, "；".join(notes)))
        if not ok:
            problems.append(f"範例 {case.name}：{'；'.join(notes)}")

    fallbacks = policy.fallback_decisions
    if fallbacks:
        problems.append(f"有 {fallbacks} 次退回 baseline（原因 {dict(policy.fallback_reasons)}），結果不是模型的輸出")

    return VerifyReport(
        path=path, sha256=sha256, sha_ok=sha_ok, output_ok=output_ok, output_note=output_note,
        strategy_version=policy.strategy_version, cases=tuple(results),
        fallbacks=fallbacks, problems=tuple(problems),
    )


def verify_checkpoint(
    path: str | Path,
    *,
    expected_sha: str | None = None,
    cases: Sequence[SampleCase] = (),
    device: str = "cpu",
) -> VerifyReport:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{path}")

    sha = sha256_file(path)
    backend = TorchScriptBackend(path, device)
    policy = ModelPolicy(backend, model_version=f"{path.stem}-{sha[:8]}", checkpoint_sha256=sha)

    def output_check() -> tuple[bool, str]:
        torch = backend._torch
        with torch.inference_mode():
            out = backend.model(torch.zeros(1, FEATURE_SIZE, dtype=torch.float32, device=device))
        ok = (
            tuple(out.shape) == (1, ACTION_SPACE_SIZE)
            and out.dtype == torch.float32
            and bool(torch.isfinite(out).all())
        )
        return ok, f"shape={tuple(out.shape)} dtype={out.dtype}"

    return verify_policy(
        policy, cases, sha256=sha, expected_sha=expected_sha, path=str(path), output_check=output_check,
    )


def format_report(report: VerifyReport) -> str:
    mark = lambda v: "—" if v is None else ("✅" if v else "❌")  # noqa: E731
    lines = [
        f"檔案：{report.path}",
        f"{mark(report.sha_ok)} sha256：{report.sha256}",
        f"{mark(report.output_ok)} 輸出格式：{report.output_note or '未檢查'}",
        f"策略版本：{report.strategy_version}（寫進 JSONL 的 strategy_version 要與此相同）",
        f"範例：{sum(c.ok for c in report.cases)}/{len(report.cases)} 通過；退回 baseline {report.fallbacks} 次",
    ]
    lines += [f"  ❌ {c.name}：{c.note}" for c in report.cases if not c.ok]
    lines.append("✅ 模型可接入" if report.ok else "❌ 有問題：\n  - " + "\n  - ".join(report.problems))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="核對模型端交付的 TorchScript 權重")
    parser.add_argument("checkpoint")
    parser.add_argument("--sha256", default=None, help="模型端交付的雜湊（前 8 碼以上）")
    parser.add_argument("--samples", default=None, help="模型端交付的合法出牌範例 JSON")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None, help="把核對結果存成 JSON")
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.samples) if args.samples else []
        report = verify_checkpoint(args.checkpoint, expected_sha=args.sha256, cases=cases, device=args.device)
    except (OSError, ValueError, ImportError) as exc:
        print(f"❌ {exc}")
        return 1

    print(format_report(report))
    if not args.samples:
        print("（沒有給 --samples：只驗了雜湊與輸出格式，尚未核對預期動作）")
    if args.out:
        atomic_write_json(args.out, report.to_dict())
        print(f"已儲存：{args.out}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())