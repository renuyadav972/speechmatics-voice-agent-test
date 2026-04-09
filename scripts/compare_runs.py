"""Compare per-turn timing JSON files written by the agent.

Usage:
    uv run python scripts/compare_runs.py runs/*.json
    uv run python scripts/compare_runs.py runs/call-X-deepgram.json runs/call-Y-speechmatics-smart.json
"""

from __future__ import annotations

import glob
import json
import statistics
import sys
from pathlib import Path


def load_run(path: Path) -> dict:
    return json.loads(path.read_text())


def fmt_ms(seconds: float | None) -> str:
    if seconds is None:
        return "    -"
    return f"{seconds * 1000:5.0f}"


def stage_latencies(turn: dict) -> dict[str, float | None]:
    """Per-stage latencies from one turn dict."""
    t_user = turn.get("t_user_stopped")
    t_stt = turn.get("t_stt_callback")
    t_llm = turn.get("t_llm_done")
    t_tts = turn.get("t_first_tts_chunk")
    return {
        "vad→stt": (t_stt - t_user) if (t_user is not None and t_stt is not None) else None,
        "stt→llm": (t_llm - t_stt) if (t_stt is not None and t_llm is not None) else None,
        "llm→tts": (t_tts - t_llm) if (t_llm is not None and t_tts is not None) else None,
        "perceived (vad→tts)": (t_tts - t_user) if (t_user is not None and t_tts is not None) else None,
    }


def summarize(run: dict) -> dict:
    label = run["backend"]
    if run.get("profile"):
        label = f"{label}/{run['profile']}"
    label = f"{label}  ({run['call_id'][:12]})"
    turns = run.get("turns", [])

    per_stage_values: dict[str, list[float]] = {
        "vad→stt": [],
        "stt→llm": [],
        "llm→tts": [],
        "perceived (vad→tts)": [],
    }
    for t in turns:
        for k, v in stage_latencies(t).items():
            if v is not None:
                per_stage_values[k].append(v)

    aggs = {}
    for k, vals in per_stage_values.items():
        if vals:
            aggs[k] = {
                "n": len(vals),
                "mean": statistics.mean(vals),
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
            }
        else:
            aggs[k] = {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"label": label, "turns": turns, "aggs": aggs}


def main() -> None:
    paths: list[Path] = []
    for arg in sys.argv[1:]:
        paths.extend(Path(p) for p in glob.glob(arg))
    if not paths:
        print(__doc__)
        sys.exit(2)

    runs = [summarize(load_run(p)) for p in sorted(paths)]

    # Per-turn detail per run
    for r in runs:
        print(f"\n=== {r['label']} ===")
        print(f"{'turn':>4}  {'vad→stt':>8}  {'stt→llm':>8}  {'llm→tts':>8}  {'perceived':>10}  transcript")
        for t in r["turns"]:
            sl = stage_latencies(t)
            print(
                f"{t.get('turn_index', '?'):>4}  "
                f"{fmt_ms(sl['vad→stt']):>8}  "
                f"{fmt_ms(sl['stt→llm']):>8}  "
                f"{fmt_ms(sl['llm→tts']):>8}  "
                f"{fmt_ms(sl['perceived (vad→tts)']):>10}  "
                f"{(t.get('transcript') or '')[:60]}"
            )

    # Summary table across runs
    print(f"\n{'=' * 80}")
    print("SUMMARY (median ms per stage)")
    print(f"{'=' * 80}")
    header = f"{'run':<40}  {'n':>3}  {'vad→stt':>8}  {'stt→llm':>8}  {'llm→tts':>8}  {'perceived':>10}"
    print(header)
    print("-" * len(header))
    for r in runs:
        a = r["aggs"]
        n = a["perceived (vad→tts)"]["n"]
        print(
            f"{r['label']:<40}  {n:>3}  "
            f"{fmt_ms(a['vad→stt']['median']):>8}  "
            f"{fmt_ms(a['stt→llm']['median']):>8}  "
            f"{fmt_ms(a['llm→tts']['median']):>8}  "
            f"{fmt_ms(a['perceived (vad→tts)']['median']):>10}"
        )


if __name__ == "__main__":
    main()
