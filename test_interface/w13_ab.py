"""W13 真人交叉試打。局前核版本，局後讀既有紀錄，不掛入每步操作。"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from src.control.release import file_digests, package_versions, sha256_file, tree_sha256
from src.control.step_trace import load_trace
from src.control.util import atomic_write_json, p95
from src.rules.rule import RULESET_VERSION

BUNDLE = Path("models/W12")
STABLE = Path("models/bc_v2.pt")
CASES = Path("models/bc_v2_expected_actions.json")
GROUPS = {"A": "100k", "B": "1m"}
PLAN = (("T01", "東", "A"), ("T01", "東", "B"), ("T02", "南", "B"), ("T02", "南", "A"))


def read(path):
    """讀取原始 JSON，保留缺檔或格式錯誤。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    """以 Excel 可辨識的 UTF-8 匯出由程式管理的報表。"""
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def deployment(version):
    """沿用 W12 的兩份獨立部署檔。"""
    return BUNDLE / "deploy" / GROUPS[version] / "bc_v2.pt"


def inventory(root):
    """版本以實際檔案內容為準，涵蓋未提交整合修改及巢狀模板。"""
    paths = [root / STABLE, root / CASES, root / BUNDLE / "model_manifest.json"]
    for folder in ("src", "test_interface"):
        paths.extend((root / folder).rglob("*.py"))
    templates = [p for p in (root / "data/samples").rglob("*") if p.is_file()
                 and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                 and "failed" not in p.parent.relative_to(root).as_posix()]
    if not templates:
        raise ValueError("找不到 data/samples 模板")
    paths.extend(templates)
    for version in GROUPS:
        path = root / deployment(version)
        if path.is_file():
            paths.append(path)
    return file_digests(root, paths)


def versions(root):
    """檢查部署權重與穩定版的交付雜湊，缺一版僅供操作測試。"""
    files = inventory(root)
    manifest = read(root / BUNDLE / "model_manifest.json")
    stable = read(root / CASES)["model_sha256"]
    if files[CASES.as_posix()] != manifest["inputs_sha256"] or files[STABLE.as_posix()] != stable:
        raise ValueError("穩定版權重或驗證樣本不符")
    models = {}
    for version, group in GROUPS.items():
        digest = files.get(deployment(version).as_posix())
        if digest is None:
            continue
        if digest != manifest[group]["deploy"]:
            raise ValueError(f"{version} 部署權重不符")
        models[version] = digest
    if not models or len(set(models.values())) != len(models):
        raise ValueError("缺少可用模型或兩版權重相同")
    components = {}
    for prefix in ("src/rules/", "src/perception/", "src/strategy/", "src/control/", "data/samples/", "test_interface/"):
        subset = {k: v for k, v in files.items() if k.startswith(prefix)}
        if not subset:
            raise ValueError(f"缺少 {prefix}")
        components[prefix] = tree_sha256(subset)
    return dict(files=files, tree=tree_sha256(files), components=components, models=models,
                stable=stable, rules=RULESET_VERSION, packages=package_versions())


def copy_snapshot(source, dest, spec):
    """複製到全新目錄，按來源列舉的相對路徑複製，避免覆寫工作區。"""
    files = inventory(source)
    if files != spec["files"] or tree_sha256(files) != spec["tree"]:
        raise ValueError("凍結檔案不一致")
    dest.mkdir(parents=True, exist_ok=False)
    for name in files:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    if inventory(dest) != files:
        raise ValueError("副本核對失敗")


def initialize(folder):
    """建立試打清單、備份及分場地 W14 待辦，不啟動遊戲。"""
    spec = versions(Path.cwd())
    folder.mkdir(parents=True, exist_ok=False)
    copy_snapshot(Path.cwd(), folder / "snapshot", spec)
    atomic_write_json(folder / "versions.json", spec)
    write_csv(folder / "schedule.csv", [
        dict(slot=i, table=table, order=(i-1)%2+1, seat=seat, version=v, group=GROUPS[v],
             sha256=spec["models"].get(v, "缺版"), opponents="G01（暫定）", status="預排")
        for i, (table, seat, v) in enumerate(PLAN, 1)])
    write_csv(folder / "random_schedule.csv", [
        dict(slot=i, version=v, group=GROUPS[v], sha256=spec["models"][v], opponents="隨機", seat="選填")
        for i, (_, _, v) in enumerate(PLAN, 1) if v in spec["models"]])
    write_csv(folder / "w14.csv", [
        dict(day="D1", venue="custom_page", task="至少 1000 次操作，記全部嘗試及 P50、P95", status="待測"),
        dict(day="D2", venue="custom_page", task="固定版本三批各 20 局，逐局列無介入率及失敗步", status="待測"),
        dict(day="D3", venue="real_table", task="確認候選及對照部署雜湊後輪座交叉試打", status="待確認人員與日期"),
        dict(day="D4", venue="real_table", task="交局號、結算或中止、代打、改選及人工開局", status="待測"),
        dict(day="D5", venue="分場封存", task="分開封存兩場地報表，核對版本及還原", status="待驗")])
    print("可用版本", *spec["models"], "穩定版", spec["stable"][:8])


def restore(folder, dest):
    """僅還原到新目錄，驗證檔案及穩定版實載結果。"""
    spec = read(folder / "versions.json")
    copy_snapshot(folder / "snapshot", dest, spec)
    subprocess.run([sys.executable, "-B", "-m", "src.control.model_verify", str(STABLE),
                    "--sha256", spec["stable"], "--samples", str(CASES),
                    "--out", "restore_check.json"], cwd=dest, check=True)
    check = read(dest / "restore_check.json")
    if not check["ok"] or not check["cases"] or check["fallbacks"] or check["sha256"] != spec["stable"]:
        raise ValueError("還原驗證未通過")
    print("還原核對完成", spec["tree"], dest)


def alias(value):
    """只接受短代號，避免記錄對手真名與試算表公式。"""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,23}", value):
        raise argparse.ArgumentTypeError("請用英數代號，可含底線與連字號")
    return value


def next_random_slot(folder, spec):
    """以最近有實際操作的隨機局推進 ABBA，固定桌和未出手的嘗試不占位。"""
    slots = [i for i, (_, _, v) in enumerate(PLAN, 1) if v in spec["models"]]
    runs = sorted((p for p in folder.iterdir() if p.is_dir() and p.name.isdigit()),
                  key=lambda p: int(p.name), reverse=True)
    for run in runs:
        entry = read(run / "entry.json")
        if not entry.get("random_table", False):
            continue
        if not (run / "exit.json").exists():
            raise ValueError(f"{run.name} 尚未收尾，請先確認前一個程序已結束，再另建批次")
        row = inspect(run, spec)
        if row["ui_actions"]:
            return slots[(slots.index(row["slot"]) + 1) % len(slots)]
    return slots[0]


def play(folder, args):
    """預設只預覽。真人局由新程序執行，獨立目錄保留每次重試。"""
    spec = read(folder / "versions.json")
    if versions(Path.cwd()) != spec:
        raise ValueError("程式、模板、環境或權重已變動，請另建批次")
    slot = next_random_slot(folder, spec) if args.random_table else args.slot
    table, seat, v = PLAN[slot-1]
    if v not in spec["models"]:
        raise ValueError(f"缺少 {v}，請選另一版做操作驗證")
    if not args.random_table and len(set(args.players)) != 3:
        raise ValueError("三位對手須使用不同代號")
    number = 1 + max([int(p.name) for p in folder.glob("[0-9]*") if p.is_dir() and p.name.isdigit()] or [0])
    run = folder / f"{number:03d}"
    cmd = [sys.executable, "-B", "-m", "test_interface.run_real_loop",
           "--checkpoint", str(deployment(v)), "--policy", "model", "--auto-melds", "--hand-reuse",
           "--trace", "--template-workers", "4", "--log-dir", str(run), "--delay", str(args.delay),
           "--max-steps", str(args.max_steps)]
    if getattr(args, "repeat_hover", False):
        cmd.append("--repeat-hover")
    if getattr(args, "multi_chi", False):
        cmd.append("--multi-chi")
    if args.dealer is not None:
        cmd.extend(["--dealer", str(args.dealer)])
    if args.round_wind is not None:
        cmd.extend(["--round-wind", str(args.round_wind)])
    label = f"隨機桌 第 {slot} 格，座位 {args.seat or '未知'}" if args.random_table else f"{table} 預排 {seat} 實際 {args.seat}"
    print(f"第 {number} 次，{label}，{v} {GROUPS[v]}，{spec['models'][v][:8]}", flush=True)
    if not args.live:
        print("預覽，未啟動真人桌。")
        return 0
    run.mkdir()
    atomic_write_json(run / "entry.json", dict(slot=slot, random_table=args.random_table, seat=args.seat, players=args.players or [],
                      changed=args.changed, tree=spec["tree"], version=v, order=number,
                      started=datetime.now(timezone.utc).isoformat(), command=cmd[4:]))
    result = subprocess.run(cmd, check=False)
    atomic_write_json(run / "exit.json", {"returncode": result.returncode})
    print("局後編號", number, "請核對結算，未完成局自動列入中止統計。")
    return result.returncode

def inspect(run, spec, *, include_samples=False):
    """讀取單次嘗試，只有真結算與正確版本才可進入配對。"""
    entry = read(run / "entry.json")
    slot = entry["slot"]
    random_table = entry.get("random_table", False)
    if type(random_table) is not bool or not 1 <= slot <= len(PLAN):
        raise ValueError("桌別或 slot 不符")
    if random_table:
        if entry["players"] or entry["changed"] or entry["seat"] not in (None, *"東南西北"):
            raise ValueError("隨機桌資料不符")
    elif len(entry["players"]) != 3 or len(set(entry["players"])) != 3:
        raise ValueError("對手代號不符")
    table, seat, v = PLAN[slot-1]
    if entry["tree"] != spec["tree"] or entry["version"] != v or entry["order"] != int(run.name):
        raise ValueError("嘗試編號或版本不符")
    row = dict(order=entry["order"], slot=slot, table="random" if random_table else table,
               version=v, seat=entry["seat"], ui_actions=0, ui_success=0, latency_p95_ms=None,
               players="|".join(entry["players"]), changed=entry["changed"], started=entry["started"],
               game_id="", strategy="", sha256="", finished=False, reason="missing_game",
               steps=0, failed=0, interventions=0, fallback=0, override=0, manual_start=0,
               takeover=False, score=None, result="", eligible=False, status="缺紀錄")
    games = list(run.glob("*.game.json"))
    if not games:
        if (run / "exit.json").exists():
            row["reason"] = f"no_game_exit_{read(run / 'exit.json')['returncode']}"
        return row
    if len(games) != 1:
        raise ValueError("同一嘗試有多個局號")
    game = read(games[0])
    gid = games[0].name.removesuffix(".game.json")
    if gid != game["game_id"]:
        raise ValueError("檔名與局號不符")
    row["game_id"] = gid
    if not game["complete"] or not game["summary"]:
        row.update(reason="incomplete", status="中斷或尚未收尾")
        return row
    summary = game["summary"]
    if summary["game_id"] != gid or summary["steps"] != len(game["steps"]):
        raise ValueError("摘要不符")
    finished = summary["finished"] is True and summary["reason"] == "game_over"
    row.update(finished=finished, reason=summary["reason"], steps=summary["steps"],
               ui_actions=summary["ui_actions"], ui_success=summary.get("ui_success"),
               latency_p95_ms=summary.get("latency_p95_ms"),
               failed=summary["failed"], interventions=summary["interventions"])
    if include_samples:
        row["_latencies"] = summary.get("latencies_ms", [])
    trace = run / f"{gid}.trace.jsonl"
    header, steps = load_trace(trace)
    if (not header or header["game_id"] != gid or header["venue"] != "real_table"
            or len(steps) != row["steps"] or sum(s["ui_action_executed"] for s in steps) != summary["ui_actions"]):
        raise ValueError("trace 場地、局號或步數不符")
    row.update(strategy=header["strategy_version"], sha256=header["checkpoint_sha256"])
    if row["sha256"] != spec["models"][v] or row["strategy"] != f"model_bc_v2-{row['sha256'][:8]}":
        raise ValueError("實載版本與排程不符")
    for index, (step, record) in enumerate(zip(steps, game["steps"], strict=True)):
        if (step["game_id"] != gid or step["venue"] != "real_table"
                or step["step"] != index or record["index"] != index
                or step["ui_action_executed"] != record["ui_action_executed"]
                or step["state_verified"] != record["state_verified"]
                or (step["ui_action_executed"] and step["executed_action_id"] != record["action_id"])):
            raise ValueError(f"第 {index} 步不符")
        for key in ("fallback", "override", "manual_start"):
            row[key] += int(bool(step[key]))
    row["takeover"] = (run / "takeover.json").is_file()
    if (run / "settlement.json").exists():
        result = read(run / "settlement.json")
        if result["game_id"] != gid or not finished or type(result["score"]) is not int:
            raise ValueError("結算不符")
        row.update(score=result["score"], result=result["result"], takeover=row["takeover"] or result["takeover"])
    problems = ["隨機桌"] if random_table else []
    for bad, label in [(not finished, "未完成"), (not steps, "無決策"),
                       (finished and row["score"] is None, "缺結算"),
                       (not random_table and seat != row["seat"], "座位變動"), (row["changed"], "換人"),
                       (row["fallback"], "代打"), (row["override"], "改選"),
                       (row["takeover"], "接手"), (row["interventions"], "介入"),
                       (row["failed"] or summary["skipped"] or summary["extra_clicks"], "操作異常"),
                       (summary["verified_actions"] != summary["ui_actions"] or not summary["ui_actions"], "未驗證"),
                       (len(spec["models"]) < 2, "單版")]:
        if bad:
            problems.append(label)
    row.update(status="、".join(problems) or "可配對", eligible=not problems)
    return row


def summarize(rows):
    """按實際順序取最早的完整配對，保留所有重試，不以分數挑局。"""
    fixed = [r for r in rows if r["table"] != "random"]
    random_rows = [r for r in rows if r["table"] == "random"]
    pairs = []
    for start in (1, 3):
        left, right = [[r for r in fixed if r["slot"] == s and r["eligible"]] for s in (start, start+1)]
        pair = next(((a, b) for a in left for b in right if a["order"] < b["order"]
                     and a["players"] == b["players"]), None)
        if pair:
            pairs.append(dict(table=PLAN[start-1][0], games=[r["game_id"] for r in pair],
                              players=pair[0]["players"], scores={r["version"]: r["score"] for r in pair}))
        else:
            pairs.append(dict(table=PLAN[start-1][0], games=[], missing="順序或對手不符" if left and right
                              else [s for s, group in ((start, left), (start+1, right)) if not group]))
    cross = (all(p["games"] for p in pairs) and set(pairs[0]["players"].split("|")) == set(pairs[1]["players"].split("|"))
             and max(r["order"] for r in rows if r["game_id"] in pairs[0]["games"])
             < min(r["order"] for r in rows if r["game_id"] in pairs[1]["games"]))
    return dict(totals=totals_by_version(fixed), random_totals=totals_by_version(random_rows),
                pairs=pairs, missing_pairs=sum(not p["games"] for p in pairs),
                crossover_issue="兩桌對手或先後不符" if not cross and all(p["games"] for p in pairs) else None,
                crossover_complete=cross)


def totals_by_version(rows):
    """按版本彙總。只對有結算的局計分，延遲以逐次 UI 樣本計算。"""
    totals = {}
    for v in GROUPS:
        games = [r for r in rows if r["version"] == v]
        finished = sum(r["finished"] for r in games)
        scores = [r["score"] for r in games if r["score"] is not None]
        samples = [ms for r in games for ms in r.get("_latencies", [])]
        actions = sum(r["ui_actions"] for r in games)
        success = sum(r["ui_success"] for r in games) if all(r["ui_success"] is not None for r in games) else None
        totals[v] = dict(attempts=len(games), finished=finished, unfinished=len(games)-finished,
                         played=sum(bool(r["ui_actions"]) for r in games),
                         net_score=sum(scores) if scores else None, ui_actions=actions, ui_success=success,
                         success_rate=success/actions if actions and success is not None else None,
                         latency_samples=len(samples), latency_p95_ms=p95(samples),
                         settled=sum(r["score"] is not None for r in games),
                         **{k:sum(r[k] for r in games) for k in
                            ("fallback", "override", "changed", "takeover", "manual_start", "interventions")})
    return totals


def report(folder, spec):
    """由原始紀錄重建報表，版本錯誤和重複局號不可計入。"""
    rows, errors, seen = [], [], set()
    runs = sorted((p for p in folder.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p:int(p.name))
    for run in runs:
        try:
            row = inspect(run, spec, include_samples=True)
            if row["game_id"] and row["game_id"] in seen:
                raise ValueError("重複局號")
            seen.add(row["game_id"])
            rows.append(row)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"{run.name} {exc}")
    result = dict(**summarize(rows), tree=spec["tree"], errors=errors, games=rows)
    for row in rows:
        row.pop("_latencies", None)
    if errors:
        result["crossover_complete"] = False
    if rows or errors:
        write_csv(folder / "games.csv", rows or [dict(status="紀錄無效，請查 report.json")])
    atomic_write_json(folder / "report.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "games"}, ensure_ascii=False, indent=2))
    return int(bool(errors))


def main(argv=None):
    """命令列只在 play 明確指定 --live 時啟動一次桌面操作。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("init")
    commands.add_parser("report")
    commands.add_parser("restore").add_argument("dest", type=Path)
    start = commands.add_parser("play")
    start.add_argument("slot", type=int, nargs="?", choices=range(1, 5))
    start.add_argument("--repeat-hover", action="store_true", help="恢復出牌第二下的重複懸停")
    start.add_argument("--multi-chi", action="store_true", help="開放模型選擇多組吃牌，核對選單後單點")
    start.add_argument("--random-table", action="store_true", help="隨機對手，依 ABBA 自動選版，不計入正式配對")
    start.add_argument("--seat", choices=list("東南西北"))
    start.add_argument("--players", nargs=3, type=alias)
    start.add_argument("--changed", action="store_true")
    start.add_argument("--live", action="store_true")
    start.add_argument("--delay", type=int, default=0, help="模型載入後的倒數秒數，預設不倒數")
    start.add_argument("--max-steps", type=int, default=40)
    start.add_argument("--dealer", type=int, choices=range(4))
    start.add_argument("--round-wind", type=int, choices=range(4))
    commands.add_parser("takeover").add_argument("order", type=int)
    end = commands.add_parser("settle")
    end.add_argument("order", type=int)
    end.add_argument("score", type=int)
    end.add_argument("--result", choices=["自摸", "胡牌", "放槍", "流局", "其他"], required=True)
    end.add_argument("--takeover", action="store_true")
    args = parser.parse_args(argv)
    folder = args.folder
    if args.action == "init":
        initialize(folder)
    elif args.action == "restore":
        restore(folder, args.dest)
        return 0
    elif args.action == "play":
        if args.random_table:
            if args.slot is not None or args.players or args.changed:
                parser.error("隨機桌自動排版，不填 slot、--players 或 --changed")
        elif args.slot is None or not args.players or not args.seat:
            parser.error("固定桌須指定 slot、--players 和 --seat")
        if args.max_steps < 1 or args.delay < 0:
            parser.error("步數須為正，倒數不得為負")
        code = play(folder, args)
        if not args.live:
            return code
        return report(folder, read(folder / "versions.json")) or code
    spec = read(folder / "versions.json")
    if args.action == "takeover":
        run = folder / f"{args.order:03d}"
        entry = read(run / "entry.json")
        atomic_write_json(run / "takeover.json", {"order": entry["order"]})
    if args.action == "settle":
        run = folder / f"{args.order:03d}"
        row = inspect(run, spec)
        if not row["finished"] or not row["steps"]:
            raise ValueError("尚未完成有效牌局，不能補填結算")
        with (run / "settlement.json").open("x", encoding="utf-8") as out:
            json.dump(dict(game_id=row["game_id"], score=args.score, result=args.result,
                           takeover=args.takeover), out, ensure_ascii=False)
    return report(folder, spec)


if __name__ == "__main__":
    raise SystemExit(main())

