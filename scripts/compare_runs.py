#!/usr/bin/env python
"""Put models side by side from finished runs: what they can solve, and what it costs.

    python scripts/compare_runs.py thinking-off=<run dir> thinking-on=<run dir>

Every case counts. A reply cut off by the token budget, or a failed request, is
"not solved" rather than dropped, so a model cannot look better by not finishing.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from llm_bench_local import persist


def summarise(rows: list[dict]) -> dict[str, dict]:
    """model -> solved, total, seconds, per-capability and per-tier [solved, total]."""
    latest = {(r["model"], r["capability"], r["case_id"]): r
              for r in rows if r.get("finished", True)}
    out: dict[str, dict] = {}
    for (model, capability, _), r in latest.items():
        m = out.setdefault(model, {
            "solved": 0.0, "total": 0, "seconds": 0.0, "truncated": 0, "latencies": [],
            "capability": defaultdict(lambda: [0.0, 0]), "tier": defaultdict(lambda: [0.0, 0])})
        score = r.get("score") or 0.0
        m["solved"] += score
        m["total"] += 1
        m["truncated"] += bool(r.get("truncated"))
        if r.get("latency_s") is not None:
            m["seconds"] += r["latency_s"]
            m["latencies"].append(r["latency_s"])
        for key in (("capability", capability), ("tier", r.get("tier") or "?")):
            pair = m[key[0]][key[1]]
            pair[0] += score
            pair[1] += 1
    for m in out.values():
        m["median_s"] = median(m["latencies"]) if m["latencies"] else None
        m["solved_per_minute"] = 60 * m["solved"] / m["seconds"] if m["seconds"] else None
    return out


def markdown(label: str, table: dict[str, dict]) -> str:
    lines = [f"## {label}", "",
             "| model | solved | cases | median s | solved per minute | cut off |",
             "|---|---|---|---|---|---|"]
    ranked = sorted(table.items(), key=lambda kv: -kv[1]["solved"] / kv[1]["total"])
    for model, m in ranked:
        speed = "" if m["solved_per_minute"] is None else f"{m['solved_per_minute']:.1f}"
        mid = "" if m["median_s"] is None else f"{m['median_s']:.2f}"
        lines.append(f"| {model} | {100 * m['solved'] / m['total']:.0f}% | {m['total']} "
                     f"| {mid} | {speed} | {m['truncated']} |")
    for group in ("capability", "tier"):
        keys = sorted({k for m in table.values() for k in m[group]})
        lines += ["", "| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for model, m in ranked:
            cells = [f"{100 * m[group][k][0] / m[group][k][1]:.0f}%" if k in m[group] else ""
                     for k in keys]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for arg in argv:
        label, _, folder = arg.rpartition("=")
        cases = Path(folder) / "cases.jsonl"
        if not cases.is_file():
            print(f"no cases.jsonl in {folder}", file=sys.stderr)
            return 1
        rows = persist.read_jsonl_objects(cases)
        print(markdown(label or Path(folder).name, summarise(list(rows))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
