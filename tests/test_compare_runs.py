import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "compare_runs", Path(__file__).parent.parent / "scripts" / "compare_runs.py")
assert _spec is not None and _spec.loader is not None
compare_runs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_runs)


def _row(case, score, **extra):
    return {"model": "m", "capability": "code-gen", "case_id": case, "tier": "T1",
            "score": score, "finished": True, "latency_s": 30.0, **extra}


def test_unscored_cases_count_as_not_solved_and_the_latest_row_wins():
    table = compare_runs.summarise([
        _row("a", 0.0), _row("a", 1.0), _row("b", None, truncated=True)])
    m = table["m"]
    assert (m["solved"], m["total"], m["truncated"]) == (1.0, 2, 1)
    assert m["solved_per_minute"] == 1.0
    assert "| m | 50% | 2 |" in compare_runs.markdown("x", table)
