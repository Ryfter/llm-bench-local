import json
import time

from typer.testing import CliRunner

from llm_bench_local import jobs as J
from llm_bench_local import jobs_cli, jobs_report
from llm_bench_local.cli import app
from llm_bench_local.client import ChatResult


def _job(**over):
    spec = {"name": "yn", "about": "yes or no", "check": "choice", "choices": ["yes", "no"],
            "variants": {"plain": {"prompt": "Q: {INPUT}"}},
            "cases": [{"id": f"c{i}", "input": str(i), "expect": "yes" if i % 2 else "no"}
                      for i in range(60)]}
    return J.Job(**(spec | over))


def test_shipped_examples_load_and_every_answer_passes_its_own_check():
    jobs = J.load_jobs([jobs_cli.EXAMPLES])
    assert len(jobs) >= 6
    for job in jobs.values():
        for case in job.cases:
            if job.check == "contains":
                assert case.reference, (job.name, case.id)
                assert J.passes(job, case.reference, case.expect), (job.name, case.id)
                # An unchanged prompt is a failed rewrite.
                assert not J.passes(job, case.input, case.expect), (job.name, case.id)
                continue
            right = case.expect if isinstance(case.expect, str) else json.dumps(case.expect)
            assert J.passes(job, right, case.expect), (job.name, case.id)
            assert J.usable(job, right) is not None, (job.name, case.id)


def test_own_cases_replace_the_examples(tmp_path):
    (tmp_path / "go-ahead").mkdir()
    (tmp_path / "go-ahead" / "cases.jsonl").write_text('{"id":"mine","input":"ok","expect":"yes"}\n')
    jobs = J.load_jobs([jobs_cli.EXAMPLES, tmp_path])
    assert [c.id for c in jobs["go-ahead"].cases] == ["mine"]


def test_checks():
    job = _job()
    assert J.passes(job, "**Yes.**", "yes")
    assert J.passes(job, '{"answer": "no"}', "no")
    assert not J.passes(job, "yes, because", "yes")
    fields = _job(check="fields")
    assert J.passes(fields, '```json\n{"use":["b","A"]}\n```', {"use": ["a", "b"]})
    assert not J.passes(fields, "nonsense", {"use": []})
    assert J.usable(job, "maybe") is None


def test_heldback_split_is_stable_and_holds_some_of_each():
    sides = [J.is_heldback(f"c{i}") for i in range(200)]
    assert sides == [J.is_heldback(f"c{i}") for i in range(200)]
    assert 50 < sum(sides) < 110


def test_verdict_needs_enough_cases_and_must_beat_guessing():
    job = _job()
    assert J.decide(job, [9, 9]) == "not-enough-cases"
    assert J.decide(job, [19, 20]) == "local"
    assert J.decide(job, [13, 20]) == "draft"
    assert J.decide(job, [5, 20]) == "frontier"
    skewed = _job(cases=[{"id": str(i), "input": "x", "expect": "yes"} for i in range(19)]
                  + [{"id": "n", "input": "x", "expect": "no"}])
    assert J.decide(skewed, [19, 20]) == "draft"


class _Fake:
    """Answers correctly: odd numbers are 'yes'."""
    def __init__(self, *a, **k):
        self.calls = 0

    def ping(self):
        return True

    def get_json(self, path):
        return {"models": []}

    def post_json(self, path, body):
        return {"instance_id": body.get("model", "x")}

    def chat(self, model, prompt, **kwargs):
        self.calls += 1
        return ChatResult(text="yes" if int(prompt.split()[-1]) % 2 else "no",
                          latency_s=0.1, finish_reason="stop", prompt_tokens=5,
                          completion_tokens=1)


def test_bench_resumes_then_do_takes_the_job(tmp_path, monkeypatch):
    job = _job()
    results = tmp_path / "jobs" / "results.jsonl"
    results.parent.mkdir()
    fake = _Fake()
    run = {"client": fake, "machine": "pc", "results": results, "log": lambda _: None}
    assert J.bench({"yn": job}, ["m"], **run) == 60
    assert J.bench({"yn": job}, ["m"], **run) == 0

    monkeypatch.setenv("LLM_BENCH_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(jobs_cli, "_jobs", lambda: {"yn": job})
    monkeypatch.setattr(jobs_cli, "OpenAIClient", _Fake)
    (tmp_path / "jobs" / "machines.json").write_text('{"pc": "http://localhost:1"}')
    cli = CliRunner()
    assert cli.invoke(app, ["do", "yn"], input="3").exit_code == jobs_cli.NOT_PROVEN
    assert cli.invoke(app, ["jobs", "verdicts"]).exit_code == 0
    done = cli.invoke(app, ["do", "yn"], input="3")
    assert (done.exit_code, done.stdout.strip()) == (0, "yes")
    assert cli.invoke(app, ["jobs", "report"]).exit_code == 0
    assert "yn" in (tmp_path / "jobs" / "report.html").read_text(encoding="utf-8")

    changed = _job(variants={"plain": {"prompt": "New wording {INPUT}"}})
    monkeypatch.setattr(jobs_cli, "_jobs", lambda: {"yn": changed})
    assert cli.invoke(app, ["do", "yn"], input="3").exit_code == jobs_cli.NOT_PROVEN


def test_report_escapes_replies():
    job = _job()
    rows = [{"machine": "pc", "model": "m", "variant": "plain", "job": "yn", "case": c.id,
             "fp": J.fingerprint(job, job.variants["plain"], c), "passed": False,
             "reply": "<script>x</script>", "latency_s": 0.1} for c in job.cases]
    page = jobs_report.render({"yn": job}, rows, J.verdicts({"yn": job}, rows, {"pc": "u"}), [])
    assert "<script>x" not in page


def test_training_export_never_contains_a_heldback_case():
    job = _job()
    held = {c.input for c in job.cases if J.is_heldback(c.id)}
    rows = J.training_rows({"yn": job})
    assert rows and held
    assert not held & {r["messages"][0]["content"].removeprefix("Q: ") for r in rows}


def test_a_model_that_thinks_anyway_gets_a_second_try_with_room():
    budgets = []

    class Thinker:
        def chat(self, model, prompt, max_tokens=0, **kwargs):
            budgets.append(max_tokens)
            empty = max_tokens < 1000
            return ChatResult(text="" if empty else "yes", latency_s=1.0,
                              finish_reason="length" if empty else "stop")

    job = _job(max_tokens=20)
    reply = J.ask(Thinker(), job, job.variants["plain"], "m", "1")
    assert (reply.text, reply.latency_s, budgets) == ("yes", 2.0, [20, 2048])


def test_dated_deadline_stays_in_the_past():
    from llm_bench_local.jobs_cli import _until

    assert _until("2000-01-01T06:00") < time.time() < _until("06:00")


def test_split_examples_point_at_real_lines():
    job = J.load_jobs([jobs_cli.EXAMPLES])["vault-split"]
    for case in job.cases:
        lines = case.input.split("\n")
        assert [line.split("|")[0] for line in lines] == [str(n + 1) for n in range(len(lines))]
        starts = case.expect["starts"]
        assert starts == sorted(set(starts)) and 1 <= starts[0] and starts[-1] <= len(lines)
        assert all(lines[n - 1].split("|", 1)[1].strip() for n in starts), case.id


def test_a_word_check_alone_never_earns_a_local_verdict():
    job = _job(check="contains", choices=[],
               cases=[{"id": f"c{i}", "input": "x", "expect": {"all": ["a"]}} for i in range(60)])
    rows = [{"machine": "pc", "model": "m", "variant": "plain", "job": "yn", "case": c.id,
             "fp": J.fingerprint(job, job.variants["plain"], c), "passed": True, "reply": "a",
             "latency_s": 0.1} for c in job.cases]
    assert J.verdicts({"yn": job}, rows, {"pc": "u"})["yn"]["verdict"] == "draft"
