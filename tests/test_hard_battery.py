from pathlib import Path

from llm_bench_local.battery import load_batteries
from llm_bench_local.scoring.exact import regex_match

ROOT = Path(__file__).parent.parent


def test_hard_battery_loads_and_every_file_is_there():
    batteries = load_batteries(ROOT / "batteries-hard")
    cases = [c for b in batteries for c in b.cases]
    assert len(cases) == 14
    for case in cases:
        assert case.prompt_file and (ROOT / case.prompt_file).is_file(), case.id
        if case.scoring == "code-exec":
            assert case.tests_file and (ROOT / case.tests_file).is_file(), case.id
        else:
            assert case.pattern and case.pattern.endswith("$"), case.id


def test_puzzle_scoring_reads_the_final_answer():
    pattern = next(c.pattern for b in load_batteries(ROOT / "batteries-hard")
                   for c in b.cases if c.id == "bookings")
    for good in ("14", "so the total is **14**.", r"$\boxed{14}$"):
        assert regex_match(good, pattern), good
    for bad in ("114", "1.14", "14 is wrong, it is 15", "140"):
        assert not regex_match(bad, pattern), bad
