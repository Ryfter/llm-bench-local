from pathlib import Path

from llm_bench_local.battery import load_batteries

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
            assert case.expect and case.expect.isdigit(), case.id
