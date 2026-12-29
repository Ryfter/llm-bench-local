"""Jobs: small, checkable pieces of real work that a local model can take over.

A job is a folder holding `job.yaml` (the check and the prompt variants) and
`cases.jsonl` (inputs with known answers). Generic examples ship in `jobs/`;
your own live in the settings folder, outside any repository.

The loop is: `bench` every (model, prompt variant) on every case, pick the best
on the practice cases, then judge it on held-back cases it was not picked on.
Only a job that passes there is handed to the local model by `do`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from llm_bench_local import errors, lms_http, ollama_http, persist
from llm_bench_local.client import OpenAIClient
from llm_bench_local.scoring import _extract_json, _strip_fences

INPUT = "{INPUT}"
LOCAL_BAR = 0.9
DRAFT_BAR = 0.6
MIN_HELDBACK = 10
# Servers whose models can be loaded and unloaded for a fair, one-at-a-time run.
ENGINES = {"lmstudio": lms_http, "ollama": ollama_http}
# A choice job must also beat always answering the commonest label by this much.
GUESS_MARGIN = 0.1


class Variant(BaseModel):
    prompt: str
    schema_: bool = Field(False, alias="schema")  # constrain output to the job's schema
    think: bool = False


class Case(BaseModel):
    id: str
    input: str
    expect: Any
    # A known-good answer. Needed for `contains` cases, whose check is not an answer.
    reference: str | None = None


class Job(BaseModel):
    name: str
    about: str
    check: Literal["choice", "exact", "fields", "contains"]
    choices: list[str] = []
    output_schema: dict | None = None
    max_tokens: int = 200
    context: int = 8192
    variants: dict[str, Variant]
    cases: list[Case] = []


def load_jobs(dirs: Iterable[Path]) -> dict[str, Job]:
    """Later folders win by job name, and their cases replace the earlier ones.

    So once you have cases of your own for a job, its verdict rests on your real
    work only, never on the shipped examples.
    """
    jobs: dict[str, Job] = {}
    for root in dirs:
        if not root.is_dir():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            spec = folder / "job.yaml"
            if spec.is_file():
                data = yaml.safe_load(spec.read_text(encoding="utf-8"))
                job = Job(name=folder.name, **data)
                if folder.name in jobs:
                    job.cases = jobs[folder.name].cases
                jobs[folder.name] = job
            found = folder / "cases.jsonl"
            if found.is_file() and folder.name in jobs:
                jobs[folder.name].cases = [Case.model_validate(row)
                                           for row in persist.read_jsonl_objects(found)]
    for job in jobs.values():
        for name, variant in job.variants.items():
            if variant.prompt.count(INPUT) != 1:
                raise errors.LLMBenchError(f"{job.name}/{name}: prompt needs {INPUT} exactly once")
    return jobs


def _norm(value: object) -> str:
    return " ".join(str(value).split()).strip(" .\"'`*").casefold()


def _same(got: object, want: object) -> bool:
    if isinstance(want, list):
        return isinstance(got, list) and sorted(map(_norm, got)) == sorted(map(_norm, want))
    if isinstance(want, dict):
        return isinstance(got, dict) and got.keys() == want.keys() and all(
            _same(got[k], want[k]) for k in want)
    return _norm(got) == _norm(want)


def passes(job: Job, output: str, expect: Any) -> bool:
    if job.check in ("choice", "exact"):
        return _same(_answer(job, output), expect)
    if job.check == "fields":
        try:
            got = _extract_json(output)
        except ValueError:
            return False
        return isinstance(got, dict) and all(
            k in got and _same(got[k], v) for k, v in expect.items())
    text = output.casefold()
    return (all(w.casefold() in text for w in expect.get("all", []))
            and not any(w.casefold() in text for w in expect.get("none", [])))


def _answer(job: Job, output: str) -> str:
    """The bare answer; a schema-bound reply arrives as {"answer": ...}."""
    text = _strip_fences(output)
    if text.startswith("{"):
        try:
            got = json.loads(text)
        except ValueError:
            return text
        if isinstance(got, dict) and "answer" in got:
            return str(got["answer"])
    return text


def usable(job: Job, output: str) -> str | None:
    """What `do` may hand back, or None when the reply is not in the job's shape.

    This checks form, not truth: the verdict is what says the answers are good.
    """
    if job.check == "choice":
        answer = _norm(_answer(job, output))
        return next((c for c in job.choices if _norm(c) == answer), None)
    if job.check == "fields":
        try:
            got = _extract_json(output)
        except ValueError:
            return None
        return json.dumps(got) if isinstance(got, dict) else None
    return _strip_fences(output) or None


def ask(client: OpenAIClient, job: Job, variant: Variant, model: str, text: str):
    response_format = None
    if variant.schema_ and job.output_schema:
        response_format = {"type": "json_schema", "json_schema": {
            "name": "answer", "strict": True, "schema": job.output_schema}}
    roomy = max(job.max_tokens * 8, 2048)

    def call(budget: int):
        return client.chat(model, variant.prompt.replace(INPUT, text), max_tokens=budget,
                           response_format=response_format,
                           reasoning_effort=None if variant.think else "none")

    reply = call(roomy if variant.think else job.max_tokens)
    if reply.truncated and not reply.text.strip() and not variant.think:
        # Some models think even when told not to, and use up the whole budget.
        first = reply.latency_s
        reply = call(roomy)
        reply.latency_s += first
    return reply


def is_heldback(case_id: str) -> bool:
    return int(hashlib.sha256(case_id.encode()).hexdigest(), 16) % 10 < 4


def fingerprint(job: Job, variant: Variant, case: Case) -> str:
    blob = json.dumps([variant.prompt, variant.schema_, variant.think, case.input,
                       case.expect, job.check, job.max_tokens], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def prompt_hash(job: Job, variant: Variant) -> str:
    """Changes whenever the wording or the format rules do, which voids a verdict."""
    blob = json.dumps([variant.prompt, variant.schema_, variant.think, job.output_schema,
                       job.choices, job.check, job.max_tokens], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def done_keys(results: Path) -> set[tuple]:
    if not results.is_file():
        return set()
    return {(r["machine"], r["model"], r["variant"], r["job"], r["case"], r["fp"])
            for r in persist.read_jsonl_objects(results) if not r.get("error")}


def gate_open(gate: str | None, wait_s: float, give_up: Callable[[], bool]) -> bool:
    """Wait until the gate command exits 0 (for example a quiet-hours check)."""
    if not gate:
        return not give_up()
    while not give_up():
        if subprocess.run(gate, shell=True, check=False, capture_output=True).returncode == 0:
            return True
        time.sleep(wait_s)
    return False


def bench(jobs: dict[str, Job], models: list[str], *, client: OpenAIClient, machine: str,
          results: Path, gate: str | None = None, deadline: float | None = None,
          wait_s: float = 300.0, engine: str = "lmstudio",
          log: Callable[[str], None] = print) -> int:
    """Run every missing (model, variant, case). One model is loaded at a time.

    Resumable: each answer is written as it arrives, and finished ones are skipped.
    Returns the number of answers recorded.
    """
    def late() -> bool:
        return deadline is not None and time.time() > deadline

    server = ENGINES[engine]
    done = done_keys(results)
    count = 0
    for model in models:
        todo = [(job, vname, variant, case)
                for job in jobs.values() for vname, variant in job.variants.items()
                for case in job.cases
                if (machine, model, vname, job.name, case.id,
                    fingerprint(job, variant, case)) not in done]
        if not todo:
            continue
        if not gate_open(gate, wait_s, late):
            break
        while server.loaded(client) and not late():
            log(f"{machine}: another model is loaded; waiting")
            time.sleep(wait_s)
        if late():
            break
        started = time.perf_counter()
        instance = server.load(client, model, context=max(j.context for j in jobs.values()))
        if instance is None:
            log(f"{machine}: {model} did not load")
            persist.append_jsonl(results.with_name("load-failures.jsonl"),
                                 {"machine": machine, "model": model, "at": _now()})
            continue
        load_s = round(time.perf_counter() - started, 1)
        log(f"{machine}: {model} loaded in {load_s}s, {len(todo)} answers to get")
        failures = 0
        try:
            for job, vname, variant, case in todo:
                if not gate_open(gate, wait_s, late):
                    break
                row: dict[str, Any] = {
                    "machine": machine, "model": model, "variant": vname, "job": job.name,
                    "case": case.id, "fp": fingerprint(job, variant, case), "load_s": load_s,
                    "at": _now()}
                try:
                    reply = ask(client, job, variant, instance, case.input)
                except errors.LLMBenchError as exc:
                    row["error"] = str(exc)
                    failures += 1
                    if failures >= 5:
                        log(f"{machine}: {model} failed 5 times in a row; skipping it")
                        break
                else:
                    failures = 0
                    row |= {"passed": not reply.truncated and passes(job, reply.text, case.expect),
                            "truncated": reply.truncated, "reply": reply.text,
                            "latency_s": round(reply.latency_s, 3),
                            "prompt_tokens": reply.prompt_tokens,
                            "completion_tokens": reply.completion_tokens}
                    count += 1
                persist.append_jsonl(results, row)
        finally:
            server.unload(client, instance)
    return count


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def tally(jobs: dict[str, Job], rows: Iterable[dict]) -> dict[tuple, dict]:
    """(job, machine, model, variant) -> practice and held-back scores, current cases only."""
    current = {(j.name, v, c.id): fingerprint(j, variant, c)
               for j in jobs.values() for v, variant in j.variants.items() for c in j.cases}
    latest: dict[tuple, dict] = {}
    for r in rows:
        key = (r["job"], r["variant"], r["case"])
        if not r.get("error") and current.get(key) == r["fp"]:
            latest[(r["machine"], r["model"], *key)] = r
    out: dict[tuple, dict] = {}
    for (machine, model, job, variant, case), r in latest.items():
        t = out.setdefault((job, machine, model, variant), {
            "practice": [0, 0], "heldback": [0, 0], "latency": [], "truncated": 0, "failed": []})
        side = t["heldback" if is_heldback(case) else "practice"]
        side[0] += bool(r["passed"])
        side[1] += 1
        t["latency"].append(r["latency_s"])
        t["truncated"] += bool(r.get("truncated"))
        if not r["passed"]:
            t["failed"].append((case, r["reply"][:200]))
    for t in out.values():
        t["latency"] = round(median(t["latency"]), 3)
    return out


def guess_rate(job: Job) -> float:
    if job.check != "choice" or not job.cases:
        return 0.0
    counts = Counter(_norm(c.expect) for c in job.cases)
    return max(counts.values()) / len(job.cases)


def _rate(pair: list[int]) -> float:
    return pair[0] / pair[1] if pair[1] else 0.0


def decide(job: Job, heldback: list[int]) -> str:
    passed, total = heldback
    if total < MIN_HELDBACK:
        return "not-enough-cases"
    rate = passed / total
    if rate >= LOCAL_BAR and rate >= guess_rate(job) + GUESS_MARGIN:
        return "local"
    return "draft" if rate >= DRAFT_BAR else "frontier"


def verdicts(jobs: dict[str, Job], rows: Iterable[dict], urls: dict[str, str]) -> dict[str, dict]:
    """The best (model, variant) per job, chosen on practice and judged on held-back.

    Only machines with a URL in `urls` can win, since `do` must be able to reach them.
    """
    table = tally(jobs, rows)
    out: dict[str, dict] = {}
    for job in jobs.values():
        # A half-run combination is not comparable with a finished one.
        options = [(k, t) for k, t in table.items()
                   if k[0] == job.name and k[1] in urls
                   and t["practice"][1] + t["heldback"][1] == len(job.cases)]
        if not options:
            continue
        (_, machine, model, variant), best = max(
            options, key=lambda kt: (_rate(kt[1]["practice"]), -kt[1]["latency"]))
        verdict = decide(job, best["heldback"])
        if job.check == "contains" and verdict == "local":
            verdict = "draft"  # words being present does not show the answer is good
        out[job.name] = {
            "verdict": verdict, "model": model, "variant": variant,
            "machine": machine, "url": urls[machine], "heldback": best["heldback"],
            "practice": best["practice"], "latency_s": best["latency"],
            "guess_rate": round(guess_rate(job), 2), "options_tried": len(options),
            "prompt_hash": prompt_hash(job, job.variants[variant]),
            "date": _now()[:10]}
    return out


def training_rows(jobs: dict[str, Job], style: str = "strict") -> list[dict]:
    """Chat-format examples from practice cases only.

    Held-back cases never appear, so they can still judge a model trained on these.
    """
    out = []
    for job in jobs.values():
        variant = job.variants.get(style) or next(iter(job.variants.values()))
        for case in job.cases:
            if is_heldback(case.id):
                continue
            answer = case.expect if isinstance(case.expect, str) else json.dumps(case.expect)
            if job.check == "contains":
                continue  # a list of words is a check, not an answer to learn
            out.append({"job": job.name, "messages": [
                {"role": "user", "content": variant.prompt.replace(INPUT, case.input)},
                {"role": "assistant", "content": answer}]})
    return out
