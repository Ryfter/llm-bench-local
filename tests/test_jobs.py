import json
import time

import httpx
import pytest
from typer.testing import CliRunner

from llm_bench_local import errors, jobs_cli, jobs_report, persist
from llm_bench_local import jobs as J
from llm_bench_local.cli import app
from llm_bench_local.client import ChatResult, OpenAIClient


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
    base_url = "http://localhost:1"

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
             "url": "u", "reply": "<script>x</script>", "latency_s": 0.1} for c in job.cases]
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
             "fp": J.fingerprint(job, job.variants["plain"], c), "passed": True, "reply": "a", "url": "u",
             "latency_s": 0.1} for c in job.cases]
    assert J.verdicts({"yn": job}, rows, {"pc": "u"})["yn"]["verdict"] == "draft"


_STARTS = {"type": "object", "required": ["starts"], "additionalProperties": False,
           "properties": {"starts": {"type": "array", "items": {
               "type": "integer", "minimum": 1, "maximum": 4294967295}}}}


@pytest.mark.parametrize("schema", [_STARTS, None])
@pytest.mark.parametrize("reply", ['{}', '{"starts":["1"]}', '{"starts":"1"}',
                                   '{"starts":[true]}', '{"starts":[1],"note":"x"}', '[1]'])
def test_fields_scoring_rejects_wrong_types_and_extra_fields(schema, reply):
    job = _job(name="vault-yn", check="fields", output_schema=schema)
    assert not J.passes(job, reply, {"starts": [1]})
    assert J.passes(job, '{"starts":[1]}', {"starts": [1]})


@pytest.mark.parametrize("reply", ['{}', '{"starts":["1"]}', '{"starts":[1],"note":"x"}'])
def test_do_never_hands_back_a_reply_outside_the_schema(reply):
    job = _job(check="fields", output_schema=_STARTS)
    assert J.usable(job, reply) is None
    assert J.usable(job, '{"starts":[]}') is not None


@pytest.mark.parametrize("change", ["add", "remove", "input", "expect"])
def test_a_verdict_lapses_when_the_cases_change(tmp_path, monkeypatch, change):
    job = _job()
    (tmp_path / "jobs").mkdir()
    monkeypatch.setenv("LLM_BENCH_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(jobs_cli, "_jobs", lambda: {"yn": job})
    monkeypatch.setattr(jobs_cli, "OpenAIClient", _Fake)
    J.bench({"yn": job}, ["m"], client=_Fake(), machine="pc",
            results=tmp_path / "jobs" / "results.jsonl", log=lambda _: None)
    (tmp_path / "jobs" / "machines.json").write_text('{"pc": "http://localhost:1"}')
    cli = CliRunner()
    assert cli.invoke(app, ["jobs", "verdicts"]).exit_code == 0
    assert cli.invoke(app, ["do", "yn"], input="3").exit_code == 0
    first = job.cases[0]
    if change == "add":
        job.cases.append(J.Case(id="new", input="61", expect="yes"))
    elif change == "remove":
        job.cases.pop()
    elif change == "input":
        first.input = "62"
    else:
        first.expect = "yes"
    assert cli.invoke(app, ["do", "yn"], input="3").exit_code == jobs_cli.NOT_PROVEN


@pytest.mark.parametrize("bad", ["1.0", "1.5", "0", "-1", "4294967296"])
def test_split_starts_are_positive_u32(bad):
    job = J.load_jobs([jobs_cli.EXAMPLES])["vault-split"]
    reply = f'{{"starts":[{bad}]}}'
    assert J.usable(job, reply) is None
    assert not J.passes(job, reply, {"starts": [1]})
    assert J.usable(job, '{"starts":[1,4294967295]}') is not None


def test_a_repeated_case_id_is_refused(tmp_path):
    (tmp_path / "go-ahead").mkdir()
    (tmp_path / "go-ahead" / "cases.jsonl").write_text(
        '{"id":"a","input":"x","expect":"yes"}\n{"id":"a","input":"y","expect":"no"}\n')
    with pytest.raises(errors.LLMBenchError, match="used twice"):
        J.load_jobs([jobs_cli.EXAMPLES, tmp_path])


@pytest.mark.parametrize("reply", ["piano people", "no peoples", "no people-free zones"])
def test_whole_phrases_do_not_match_inside_other_words(reply):
    job = _job(check="contains", choices=[])
    expect = {"all": ["no people"], "whole": ["no people"]}
    assert not J.passes(job, reply, expect)
    assert J.passes(job, "A bicycle. No people.", expect)


@pytest.mark.parametrize(("url", "ok"), [
    ("http://127.0.0.1:1234", True), ("http://127.0.0.1:1234/", True), ("http://[::1]:1234", True),
    ("http://localhost:1234", False), ("https://127.0.0.1:1", False),
    ("http://203.0.113.5:1234", False), ("http://127.0.0.1:1/v1", False),
    ("http://x@127.0.0.1:1", False), ("http://127.0.0.1:99999", False)])
def test_loopback_means_a_literal_address(url, ok):
    assert J.is_loopback(url) is ok


def test_a_client_can_ignore_proxy_settings(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://203.0.113.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    target = httpx.URL("http://127.0.0.1:1234")
    proxied = OpenAIClient(str(target))._http
    direct = OpenAIClient(str(target), trust_env=False)._http
    assert proxied._transport_for_url(target) is not proxied._transport
    assert direct._transport_for_url(target) is direct._transport


class _Server:
    """An LM Studio stand-in that reports the context it really loaded."""
    base_url = "http://127.0.0.1:1"
    trust_env = False
    forced: int | None = None

    def __init__(self, *a, **k):
        self.loaded: dict[str, int] = {}
        self.loads: list[int] = []
        self.chats = 0

    def ping(self):
        return True

    def get_json(self, path):
        return {"models": [{"key": k, "loaded_instances": [
            {"id": k, "config": {"context_length": c}}]} for k, c in self.loaded.items()]}

    def post_json(self, path, body):
        if path.endswith("unload"):
            self.loaded.pop(body["instance_id"], None)
            return {}
        self.loaded[body["model"]] = self.forced or body["context_length"]
        self.loads.append(body["context_length"])
        return {"instance_id": body["model"]}

    def chat(self, model, prompt, **kwargs):
        self.chats += 1
        return ChatResult(text="yes" if int(prompt.split()[-1]) % 2 else "no",
                          latency_s=0.1, finish_reason="stop")


def _private(tmp_path, server, **over):
    job = _job(name="vault-yn", **over)
    results = tmp_path / "jobs" / "results.jsonl"
    results.parent.mkdir(exist_ok=True)
    J.bench({job.name: job}, ["m"], client=server, machine="pc", results=results,
            log=lambda _: None)
    return job, results


@pytest.mark.parametrize(("url", "trust_env"), [("http://203.0.113.5:1", False),
                                                ("http://127.0.0.1:1", True)])
def test_private_jobs_are_never_sent_off_the_machine_or_through_a_proxy(tmp_path, url, trust_env):
    server = _Server()
    server.base_url, server.trust_env = url, trust_env
    with pytest.raises(errors.LLMBenchError, match="loopback"):
        _private(tmp_path, server)
    assert server.chats == 0


def test_a_verdict_stays_with_the_address_that_was_measured(tmp_path):
    job, results = _private(tmp_path, _Server())
    rows = persist.read_jsonl_objects(results)
    jobs = {job.name: job}
    assert J.verdicts(jobs, rows, {"pc": "http://127.0.0.1:1"})[job.name]["url"].endswith(":1")
    assert J.verdicts(jobs, rows, {"pc": "http://127.0.0.1:2"}) == {}
    again = _Server()
    again.base_url = "http://127.0.0.1:2"
    _private(tmp_path, again)
    assert again.chats == len(job.cases)  # answers from the old address are not reused


def test_each_job_gets_its_own_context_whatever_else_is_chosen(tmp_path):
    server = _Server()
    small, big = _job(name="vault-a", context=4096), _job(name="vault-b", context=8192)
    results = tmp_path / "results.jsonl"
    J.bench({"vault-a": small, "vault-b": big}, ["m"], client=server, machine="pc",
            results=results, log=lambda _: None)
    assert server.loads == [4096, 8192]
    assert {(r["job"], r["effective_context"]) for r in persist.read_jsonl_objects(results)} == {
        ("vault-a", 4096), ("vault-b", 8192)}


def test_a_context_the_server_did_not_honour_is_not_measured(tmp_path):
    server = _Server()
    server.forced = 2048
    _private(tmp_path, server)
    assert server.chats == 0


def test_a_changed_context_runs_again_and_voids_old_answers(tmp_path):
    _, results = _private(tmp_path, _Server())
    bigger = _job(name="vault-yn", context=16384)
    urls = {"pc": "http://127.0.0.1:1"}
    assert J.verdicts({"vault-yn": bigger}, persist.read_jsonl_objects(results), urls) == {}


@pytest.mark.parametrize("loaded", [2048, None])
def test_do_refuses_a_model_at_another_context(tmp_path, monkeypatch, loaded):
    job, _ = _private(tmp_path, _Server())
    monkeypatch.setenv("LLM_BENCH_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(jobs_cli, "_jobs", lambda: {job.name: job})
    server = _Server()
    if loaded:
        server.loaded["m"] = loaded
    monkeypatch.setattr(jobs_cli, "OpenAIClient", lambda *a, **k: server)
    (tmp_path / "jobs" / "machines.json").write_text('{"pc": "http://127.0.0.1:1"}')
    cli = CliRunner()
    assert cli.invoke(app, ["jobs", "verdicts"]).exit_code == 0
    assert cli.invoke(app, ["do", job.name], input="3").exit_code == jobs_cli.NOT_PROVEN
    assert server.chats == (0 if loaded else 1)
    server.loaded["m"] = job.context
    assert cli.invoke(app, ["do", job.name], input="3").exit_code == 0


def test_bench_command_keeps_vault_jobs_on_this_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BENCH_LOCAL_HOME", str(tmp_path))
    jobs = {"yn": _job(), "vault-yn": _job(name="vault-yn")}
    monkeypatch.setattr(jobs_cli, "_jobs", lambda: jobs)
    seen: dict = {}

    class Remote(_Fake):
        def __init__(self, url, **kwargs):
            super().__init__()
            self.base_url = url
            seen.update(kwargs)

    monkeypatch.setattr(jobs_cli, "OpenAIClient", Remote)
    cli = CliRunner()
    base = ["jobs", "bench", "--machine", "x", "--model", "m", "--url", "http://203.0.113.5:1"]
    assert cli.invoke(app, [*base, "--job", "vault-yn"]).exit_code != 0
    assert cli.invoke(app, base).exit_code == 0
    ran = persist.read_jsonl_objects(tmp_path / "jobs" / "results.jsonl")
    assert {r["job"] for r in ran} == {"yn"} and seen["trust_env"] is True


def _rows(job, *, ids=None, passed=True, **over):
    base = {"machine": "pc", "model": "m", "variant": "plain", "job": job.name, "url": "u",
            "engine": "lmstudio", "effective_context": job.context, "passed": passed,
            "reply": "r", "latency_s": 0.1}
    return [base | {"case": c.id, "fp": J.fingerprint(job, job.variants["plain"], c)} | over
            for c in job.cases[ids or slice(None)]]


@pytest.mark.parametrize("other", [{"engine": "ollama"}, {"url": "v"},
                                   {"effective_context": 4096}])
def test_runs_that_differ_are_not_added_up(other):
    job = _job()
    rows = _rows(job, ids=slice(0, 30)) + _rows(job, ids=slice(30, None), **other)
    assert J.verdicts({"yn": job}, rows, {"pc": "u"}) == {}
    assert J.finished({"yn": job}, J.tally({"yn": job}, rows)) == {}
    assert "Who is good at what" not in jobs_report.render({"yn": job}, rows, {}, [])


def test_the_report_keeps_engines_apart():
    job = _job()
    rows = _rows(job) + _rows(job, engine="ollama", passed=False)
    page = jobs_report.render({"yn": job}, rows, {}, [])
    assert "pc (lmstudio)" in page and "pc (ollama)" in page
    assert ">100%<" in page and ">0%<" in page


@pytest.mark.parametrize("engine", ["lmstudio", "ollama"])
def test_resuming_under_another_engine_runs_again(tmp_path, engine):
    job = _job()
    fake = _Fake()
    run = {"client": fake, "machine": "pc", "results": tmp_path / "r.jsonl",
           "log": lambda _: None}
    assert J.bench({"yn": job}, ["m"], engine=engine, **run) == 60
    other = "ollama" if engine == "lmstudio" else "lmstudio"
    assert J.bench({"yn": job}, ["m"], engine=other, **run) == 60
    assert J.bench({"yn": job}, ["m"], engine=engine, **run) == 0


def test_a_half_run_is_taken_again_when_the_reported_context_moved(tmp_path):
    job = _job(name="yn")
    results = tmp_path / "r.jsonl"
    persist.write_jsonl_objects(results, _rows(job, ids=slice(0, 30), url=_Server.base_url,
                                               effective_context=4096))
    assert J.bench({"yn": job}, ["m"], client=_Server(), machine="pc", results=results,
                   log=lambda _: None) == 60
    found = J.verdicts({"yn": job}, persist.read_jsonl_objects(results),
                       {"pc": _Server.base_url})
    assert found["yn"]["effective_context"] == job.context


def test_an_obsolete_row_does_not_suppress_a_current_verdict():
    job = _job()
    old = _rows(job, ids=slice(0, 1), effective_context=2048, engine="ollama", fp="obsolete")
    for rows in (old + _rows(job), _rows(job) + old):
        assert J.verdicts({"yn": job}, rows, {"pc": "u"})["yn"]["verdict"] == "local"


@pytest.mark.parametrize("change", ["cases", "prompt", "gone", "no-results", "old-format"])
def test_report_and_list_survive_an_out_of_date_verdict(tmp_path, monkeypatch, change):
    job = _job()
    rows = _rows(job, passed=False)
    saved = J.verdicts({"yn": job}, rows, {"pc": "u"})
    jobs = {"yn": job}
    if change == "cases":
        job.cases.append(J.Case(id="new", input="61", expect="yes"))
    elif change == "prompt":
        jobs = {"yn": _job(variants={"plain": {"prompt": "New {INPUT}"}})}
    elif change == "gone":
        jobs = {}
    elif change == "no-results":
        rows = []
    else:
        saved = {"yn": {"verdict": "local", "model": "m", "variant": "plain", "machine": "pc"}}
    page = jobs_report.render(jobs, rows, saved, [])
    assert "out of date" in page and "missed by the winner" not in page
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "verdicts.json").write_text(json.dumps(saved))
    monkeypatch.setenv("LLM_BENCH_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(jobs_cli, "_jobs", lambda: jobs)
    listed = CliRunner().invoke(app, ["jobs", "list"])
    assert listed.exit_code == 0
    if change not in ("gone", "no-results"):
        assert "out of date" in listed.stdout


@pytest.mark.parametrize("schema", [None, {"type": "object", "required": ["starts"]},
                                    {"type": "object", "additionalProperties": True}])
def test_generic_fields_jobs_still_score_a_subset(schema):
    job = _job(check="fields", output_schema=schema)
    reply = '{"starts":[1],"note":"x"}'
    assert J.passes(job, reply, {"starts": [1]})
    assert J.usable(job, reply) is not None
    assert not J.passes(job, '{"note":"x"}', {"starts": [1]})
    assert not J.passes(job, '{"starts":["1"],"note":"x"}', {"starts": [1]})


def test_a_generic_schema_that_forbids_extra_keys_is_obeyed():
    job = _job(check="fields", output_schema=_STARTS)
    assert not J.passes(job, '{"starts":[1],"note":"x"}', {"starts": [1]})


def test_a_private_job_wants_exact_fields_even_if_its_schema_does_not():
    job = _job(name="vault-yn", check="fields", output_schema={"type": "object"})
    assert not J.passes(job, '{"starts":[1],"note":"x"}', {"starts": [1]})


@pytest.mark.parametrize(("first", "second", "again"), [
    (4096, 8192, 30), (8192, 4096, 30), (None, 8192, 30), (4096, None, 60)])
def test_halves_from_two_contexts_are_not_full_coverage(tmp_path, first, second, again):
    job = _job()
    results = tmp_path / "r.jsonl"
    url = _Server.base_url
    persist.write_jsonl_objects(
        results, _rows(job, ids=slice(0, 30), url=url, effective_context=first)
        + _rows(job, ids=slice(30, None), url=url, effective_context=second))
    server = _Server()
    # The server now reports the job's own context, 8192: only its half is kept.
    got = J.bench({"yn": job}, ["m"], client=server, machine="pc", results=results,
                  log=lambda _: None)
    assert got == again
    rows = persist.read_jsonl_objects(results)
    assert J.verdicts({"yn": job}, rows, {"pc": url})["yn"]["effective_context"] == 8192


def test_one_context_covering_everything_is_not_loaded_again(tmp_path):
    job = _job()
    results = tmp_path / "r.jsonl"
    persist.write_jsonl_objects(results, _rows(job, url=_Server.base_url, effective_context=4096))
    server = _Server()
    assert J.bench({"yn": job}, ["m"], client=server, machine="pc", results=results,
                   log=lambda _: None) == 0
    assert server.loads == []


def test_a_private_batch_is_not_covered_by_another_context(tmp_path):
    job = _job(name="vault-yn")
    results = tmp_path / "r.jsonl"
    persist.write_jsonl_objects(results, _rows(job, url=_Server.base_url, effective_context=4096))
    server = _Server()
    assert J.bench({"vault-yn": job}, ["m"], client=server, machine="pc", results=results,
                   log=lambda _: None) == 60
