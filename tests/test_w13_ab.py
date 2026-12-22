"""W13 離線驗收。真人桌程序一律由替身攔截。"""
import json
from types import SimpleNamespace

import pytest

from src.control.util import atomic_write_json
from test_interface import w13_ab as ab


@pytest.fixture
def trial(tmp_path, monkeypatch):
    """使用獨立資料夾及兩種測試雜湊。"""
    spec = dict(tree="test", models={"A": "a"*64, "B": "b"*64})
    monkeypatch.setattr(ab, "versions", lambda root: spec)
    atomic_write_json(tmp_path / "versions.json", spec)
    return tmp_path, spec


def evidence(trial, slot, *, finished=True, players=None, changed=False, score=0, flag=None):
    """建立具有同一局號及步號的最小 game/trace 證據。"""
    folder, spec = trial
    _, seat, version = ab.PLAN[slot-1]
    order = len(list(folder.glob("[0-9]*"))) + 1
    run = folder / f"{order:03d}"
    gid = f"realloop_{order}"
    digest = spec["models"][version]
    atomic_write_json(run / "entry.json", dict(slot=slot, version=version, seat=seat, changed=changed,
                      started="2026", order=order, tree="test", players=players or ["p", "q", "r"]))
    summary = dict(game_id=gid, finished=finished, reason="game_over" if finished else "max_steps",
                   steps=1, failed=0, skipped=0, interventions=0, extra_clicks=0, ui_actions=1, verified_actions=1)
    record = dict(index=0, ui_action_executed=True, action_id="discard_1", state_verified=True)
    atomic_write_json(run / f"{gid}.game.json", dict(game_id=gid, complete=True, summary=summary, steps=[record]))
    header = dict(type="header", game_id=gid, venue="real_table", checkpoint_sha256=digest,
                  strategy_version=f"model_bc_v2-{digest[:8]}")
    step = dict(type="step", game_id=gid, venue="real_table", step=0, ui_action_executed=True,
                state_verified=True, executed_action_id="discard_1", fallback=False, override=None, manual_start=False)
    if flag:
        step[flag] = True
    (run / f"{gid}.trace.jsonl").write_text(json.dumps(header)+"\n"+json.dumps(step), encoding="utf-8")
    if finished and score is not None:
        atomic_write_json(run / "settlement.json", dict(game_id=gid, score=score, result="其他", takeover=False))
    return run


def test_full_crossover(trial):
    """保留中止後補局，淨分零分也是已結算。"""
    folder, spec = trial
    evidence(trial, 1, finished=False)
    for i in range(1, 5):
        evidence(trial, i, score=-8 if i == 1 else 0)
    assert ab.report(folder, spec) == 0
    report = ab.read(folder / "report.json")
    assert report["crossover_complete"] and report["missing_pairs"] == 0
    assert report["totals"]["A"]["unfinished"] == 1
    assert report["pairs"][0]["scores"] == {"A": -8, "B": 0}


@pytest.mark.parametrize("case", ["override", "fallback", "changed", "missing", "seat", "players", "reverse", "takeover"])
def test_not_paired(trial, case):
    """有紀錄但不合配對的原因不能消失。"""
    folder, spec = trial
    a = evidence(trial, 2 if case == "reverse" else 1, changed=case == "changed",
                 score=None if case == "missing" else 0, flag=case if case in ("override", "fallback") else None)
    b = evidence(trial, 1 if case == "reverse" else 2, players=["p", "q", "s"] if case == "players" else None)
    if case == "seat":
        atomic_write_json(a / "entry.json", dict(ab.read(a / "entry.json"), seat="西"))
    if case == "takeover":
        ab.main([str(folder), "takeover", "1"])
    result = ab.summarize([ab.inspect(x, spec) for x in (a, b)])
    assert result["missing_pairs"] == 2 and not result["crossover_complete"]


@pytest.mark.parametrize("old,new", [("real_table", "custom_page"), ("a"*64, "b"*64),
                                     ('"step": 0', '"step": 1'), ("discard_1", "discard_2")])
def test_bad_trace(trial, old, new):
    """場地、實載雜湊、步號或動作不符時不可發布有效配對。"""
    folder, spec = trial
    path = next(evidence(trial, 1).glob("*.trace.jsonl"))
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    assert ab.report(folder, spec) == 1
    assert ab.read(folder / "report.json")["errors"]


def test_settle(trial):
    """拒絕未完成局與重複輸入。"""
    folder, spec = trial
    run = evidence(trial, 1, score=None)
    cmd = [str(folder), "settle", "1", "-4", "--result", "放槍"]
    assert ab.main(cmd) == 0 and ab.inspect(run, spec)["score"] == -4
    with pytest.raises(FileExistsError):
        ab.main(cmd)
    evidence(trial, 2, finished=False)
    cmd[2] = "2"
    with pytest.raises(ValueError):
        ab.main(cmd)


def test_launch(trial, monkeypatch):
    """預覽不點擊，正式參數可由原主程式解析，缺版與環境變動禁止啟動。"""
    from test_interface.run_real_loop import build_parser

    folder, spec = trial
    calls = []

    def fake(cmd, **kw):
        """只檢查命令，不啟動任何子程序。"""
        calls.append(build_parser().parse_args(cmd[4:]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(ab.subprocess, "run", fake)
    args = [str(folder), "play", "2", "--seat", "東", "--players", "p", "q", "r", "--round-wind", "0"]
    assert ab.main(args) == 0 and not calls
    assert ab.main(args + ["--live"]) == 1
    call, = calls
    assert call.delay == 0
    assert call.trace and call.hand_reuse and call.template_workers == 4
    assert call.checkpoint == str(ab.deployment("B")) and call.auto_melds and call.round_wind == 0
    spec["models"].pop("B")
    with pytest.raises(ValueError, match="變動"):
        ab.main(args + ["--live"])
    atomic_write_json(folder / "versions.json", spec)
    with pytest.raises(ValueError, match="缺少"):
        ab.main(args + ["--live"])
    assert len(calls) == 1




def random_evidence(trial, slot, *, seat=None, **kwargs):
    """建立實際有 UI 操作的隨機局，與程序正常退出記錄。"""
    run = evidence(trial, slot, **kwargs)
    entry = ab.read(run / "entry.json")
    atomic_write_json(run / "entry.json", dict(entry, random_table=True, players=[], seat=seat))
    atomic_write_json(run / "exit.json", {"returncode": 0})
    path = next(run.glob("*.game.json"))
    game = ab.read(path)
    game["summary"].update(ui_success=1, latencies_ms=[100 * slot], latency_p95_ms=100 * slot)
    atomic_write_json(path, game)
    return run


def test_random_rotation(trial, monkeypatch):
    """預覽、沒有牌局的啟動失敗及固定桌不消耗輪替。中止局若有出手就計次。"""
    folder, spec = trial
    args = [str(folder), "play", "--random-table"]
    assert ab.main(args) == 0 and not (folder / "001").exists()
    monkeypatch.setattr(ab.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    assert ab.main(args + ["--live"]) == 1
    assert ab.next_random_slot(folder, spec) == 1
    for i in (1, 2, 3, 4, 1):
        assert ab.next_random_slot(folder, spec) == i
        random_evidence(trial, i, finished=i != 2)
        evidence(trial, 4)
    assert ab.next_random_slot(folder, spec) == 2


def test_random_totals_and_settle(trial):
    """隨機局可補結算，合併原始延遲，完全不參與正式配對。"""
    folder, spec = trial
    random_evidence(trial, 1, score=None)
    random_evidence(trial, 2, seat="西", score=-5)
    random_evidence(trial, 3, finished=False, flag="fallback")
    random_evidence(trial, 4, score=0, flag="override")
    assert ab.main([str(folder), "settle", "1", "8", "--result", "自摸"]) == 0
    result = ab.read(folder / "report.json")
    assert result["missing_pairs"] == 2 and not result["crossover_complete"]
    assert result["totals"]["A"]["attempts"] == 0
    assert all(not r["eligible"] and not r["players"] for r in result["games"])
    assert [r["seat"] for r in result["games"]] == [None, "西", None, None]
    a, b = result["random_totals"].values()
    assert a["settled"] == 2 and a["override"] == 1 and a["net_score"] == 8
    assert a["success_rate"] == 1 and a["latency_p95_ms"] == 400
    assert b["unfinished"] == 1 and b["fallback"] == 1 and b["net_score"] == -5
    assert "_latencies" not in (folder / "games.csv").read_text(encoding="utf-8")
    for slot in range(1, 5):
        evidence(trial, slot)
    assert ab.report(folder, spec) == 0
    mixed = ab.read(folder / "report.json")
    assert mixed["crossover_complete"] and mixed["random_totals"] == result["random_totals"]
    assert mixed["totals"]["A"]["attempts"] == 2


@pytest.mark.parametrize("options", [["1", "--random-table"], ["--random-table", "--changed"],
                                     ["--random-table", "--players", "p", "q", "r"],
                                     ["1"], ["--seat", "東"], ["1", "--players", "p", "q", "r"]])
def test_mode_arguments(trial, options):
    """兩種桌別的參數不能混用，固定桌仍須對手與座位。"""
    with pytest.raises(SystemExit):
        ab.main([str(trial[0]), "play", *options])


@pytest.mark.parametrize("version", ["A", "B"])
@pytest.mark.parametrize("delay_args, seconds", [([], 0), (["--delay", "5"], 5)])
def test_only_one_version(trial, monkeypatch, version, delay_args, seconds):
    """只有一個模型時用現有權重試操作。"""
    from test_interface.run_real_loop import build_parser

    folder, spec = trial
    spec["models"].pop("A" if version == "B" else "B")
    atomic_write_json(folder / "versions.json", spec)
    calls = []

    def fake(cmd, **kwargs):
        """攔截真人桌命令，檢查實際選版。"""
        calls.append(build_parser().parse_args(cmd[4:]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(ab.subprocess, "run", fake)
    assert ab.main([str(folder), "play", "--random-table", "--seat", "北", "--live", *delay_args]) == 1
    assert calls[0].delay == seconds
    assert calls[0].checkpoint == str(ab.deployment(version))
    entry = ab.read(folder / "001/entry.json")
    assert entry["random_table"] and entry["players"] == [] and entry["seat"] == "北"


def test_random_zero_actions(trial):
    """未出手即停止不輪替。"""
    folder, spec = trial
    run = random_evidence(trial, 1, finished=False)
    game_path = next(run.glob("*.game.json"))
    game = ab.read(game_path)
    game["steps"] = []
    game["summary"].update(steps=0, ui_success=0, ui_actions=0, verified_actions=0, latencies_ms=[])
    atomic_write_json(game_path, game)
    trace = next(run.glob("*.trace.jsonl"))
    trace.write_text(trace.read_text(encoding="utf-8").splitlines()[0]+"\n", encoding="utf-8")
    assert ab.next_random_slot(folder, spec) == 1

