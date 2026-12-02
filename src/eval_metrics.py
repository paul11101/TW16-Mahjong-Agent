"""Evaluation summaries and JSON/CSV report export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from src.rules.game_result import WinType
from src.eval_arena import RotatedGameResult


def summarize_eval_results(
    results: Sequence[RotatedGameResult],
) -> dict[str, int | float]:
    games = len(results)
    wins = sum(result.target_seat in result.game_result.winner_seats for result in results)
    self_draws = sum(
        result.target_seat in result.game_result.winner_seats
        and result.game_result.win_type == WinType.SELF_DRAW
        for result in results
    )
    deal_ins = sum(
        result.game_result.win_type == WinType.DISCARD_WIN
        and result.game_result.loser_seat == result.target_seat
        for result in results
    )
    draws = [result for result in results if result.game_result.win_type == WinType.DRAW]
    tenpai_draws = sum(result.target_tenpai_on_draw is True for result in draws)
    total_fans = sum(
        result.game_result.winner_fan_results[result.target_seat].total_fans
        for result in results
        if result.target_seat in result.game_result.winner_fan_results
    )
    score_delta = sum(result.target_score_delta for result in results)
    illegal_actions = sum(
        len(result.illegal_action_interceptions) for result in results
    )
    return {
        "games": games,
        "wins": wins,
        "win_rate": wins / games if games else 0.0,
        "self_draws": self_draws,
        "deal_ins": deal_ins,
        "draws": len(draws),
        "draw_tenpai_rate": tenpai_draws / len(draws) if draws else 0.0,
        "average_winning_fans": total_fans / wins if wins else 0.0,
        "average_score_delta": score_delta / games if games else 0.0,
        "total_score_delta": score_delta,
        "illegal_action_count": illegal_actions,
    }


def _csv_row(result: RotatedGameResult) -> dict[str, object]:
    game = result.game_result
    target_fans = game.winner_fan_results.get(result.target_seat)
    return {
        "wall_seed": result.wall_seed,
        "target_seat": result.target_seat,
        "dealer_seat": result.dealer_seat,
        "outcome": (
            "win"
            if result.target_seat in game.winner_seats
            else "loss"
            if game.winner_seats
            else "draw"
        ),
        "win_type": game.win_type.value,
        "target_won": result.target_seat in game.winner_seats,
        "target_self_draw": (
            result.target_seat in game.winner_seats
            and game.win_type == WinType.SELF_DRAW
        ),
        "target_deal_in": (
            game.win_type == WinType.DISCARD_WIN
            and game.loser_seat == result.target_seat
        ),
        "target_total_fans": target_fans.total_fans if target_fans else "",
        "target_fan_details": (
            json.dumps(target_fans.to_dict()["fan_details"], ensure_ascii=False)
            if target_fans
            else ""
        ),
        "target_score_delta": result.target_score_delta,
        "draw_tenpai": (
            result.target_tenpai_on_draw
            if result.target_tenpai_on_draw is not None
            else ""
        ),
        "illegal_action_count": len(result.illegal_action_interceptions),
        "illegal_action_interceptions": json.dumps(
            list(result.illegal_action_interceptions),
            ensure_ascii=False,
        ),
        "winner_seats": json.dumps(list(game.winner_seats)),
        "loser_seat": game.loser_seat if game.loser_seat is not None else "",
        "lianzhuang_count": game.lianzhuang_count,
    }


def export_eval_report(
    results: Sequence[RotatedGameResult],
    output_path: str | Path,
    *,
    metadata: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    """Write a summary and per-game details to adjacent JSON and CSV files."""
    for result in results:
        if set(result.game_result.score_delta) != {0, 1, 2, 3}:
            raise ValueError("each result must include score changes for all seats")
        if sum(result.game_result.score_delta.values()) != 0:
            raise ValueError("each game's score changes must sum to zero")

    requested_path = Path(output_path)
    base_path = requested_path.with_suffix("") if requested_path.suffix else requested_path
    json_path = base_path.with_suffix(".json")
    csv_path = base_path.with_suffix(".csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "summary": summarize_eval_results(results),
        "metadata": metadata or {},
        "games": [result.to_dict() for result in results],
    }
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = [_csv_row(result) for result in results]
    fieldnames = list(rows[0]) if rows else [
        "wall_seed",
        "target_seat",
        "dealer_seat",
        "outcome",
        "win_type",
        "target_won",
        "target_self_draw",
        "target_deal_in",
        "target_total_fans",
        "target_fan_details",
        "target_score_delta",
        "draw_tenpai",
        "illegal_action_count",
        "illegal_action_interceptions",
        "winner_seats",
        "loser_seat",
        "lianzhuang_count",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
