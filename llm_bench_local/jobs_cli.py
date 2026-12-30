"""`llm-bench-local jobs ...` and `llm-bench-local do ...`."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import typer

from llm_bench_local import errors, jobs_report, legacy, persist
from llm_bench_local import jobs as J
from llm_bench_local.client import OpenAIClient
from llm_bench_local.recorder import Recorder, write_report

app = typer.Typer(help="Benchmark your own small jobs and hand the proven ones to local models.")

EXAMPLES = Path(__file__).parent / "example_jobs"

# `do` exit codes. Anything but 0 means: do the job yourself.
NOT_PROVEN = 3
BAD_ANSWER = 4
UNREACHABLE = 5


def home() -> Path:
    """Your cases, results and verdicts. Never inside a repository."""
    return Path(legacy.env("HOME") or Path.home() / ".llm-bench-local").expanduser()


def _jobs() -> dict[str, J.Job]:
    return J.load_jobs([EXAMPLES, home() / "personal"])


def _data() -> Path:
    path = home() / "jobs"
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def _rows(name: str) -> list[dict]:
    path = _data() / name
    return persist.read_jsonl_objects(path) if path.is_file() else []


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _until(clock: str) -> float:
    """The next time the clock reads HH:MM, or exactly YYYY-MM-DDTHH:MM.

    A script that runs several benches needs the dated form: a bare time that
    has already passed means tomorrow.
    """
    if "T" in clock:
        return datetime.fromisoformat(clock).timestamp()
    now = datetime.now()
    hour, minute = map(int, clock.split(":"))
    then = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (then if then > now else then + timedelta(days=1)).timestamp()


@app.command("list")
def list_jobs() -> None:
    """Every job, how many cases it has, and its current verdict."""
    verdicts = _json(_data() / "verdicts.json")
    for name, job in sorted(_jobs().items()):
        v = verdicts.get(name)
        if not v:
            tail = "not judged yet"
        elif not J.is_current(job, v):
            tail = "out of date; bench it again"
        else:
            tail = f"{v['verdict']}  {v['model']} [{v['variant']}]"
        count = str(len(job.cases)).rjust(3)
        typer.echo(f"{name.ljust(24)} {count} cases  {tail}")


@app.command()
def bench(
    engine: str = typer.Option("lmstudio", help="lmstudio or ollama"),
    url: str = typer.Option(..., help="Server to measure, e.g. http://localhost:1234"),
    machine: str = typer.Option(..., help="Short label for that computer, e.g. pc or mac"),
    model: list[str] = typer.Option(..., "--model", help="Model key (repeatable)"),
    job: list[str] = typer.Option([], "--job", help="Only these jobs"),
    gate: str | None = typer.Option(None, help="Command that exits 0 when it is OK to use the GPU"),
    until: str | None = typer.Option(None, help="Stop at HH:MM or YYYY-MM-DDTHH:MM"),
) -> None:
    """Run every missing answer. One model at a time; safe to stop and rerun."""
    if engine not in J.ENGINES:
        raise typer.BadParameter(f"engine must be one of {', '.join(J.ENGINES)}")
    chosen = {n: j for n, j in _jobs().items() if not job or n in job}
    private = [n for n in chosen if J.local_only(n)]
    if private and not J.is_loopback(url):
        if any(J.local_only(n) for n in job):
            raise typer.BadParameter("vault jobs need a literal loopback --url, "
                                     "e.g. http://127.0.0.1:1234")
        typer.echo(f"{machine}: leaving out the vault jobs; they only run on this machine", err=True)
        chosen = {n: j for n, j in chosen.items() if n not in private}
        private = []
    # Small jobs answer in seconds; a silent three minutes is a lost request.
    client = OpenAIClient(url, timeout=180.0, trust_env=not private)
    if not client.ping():
        typer.echo(f"{machine}: no server answering", err=True)
        raise typer.Exit(UNREACHABLE)
    urls = _json(_data() / "machines.json") | {machine: url}
    persist.atomic_write_text(_data() / "machines.json", json.dumps(urls, indent=1))
    # telemetry.json maps a machine label to the command that samples it.
    command = _json(_data() / "telemetry.json").get(machine, [])
    log = _data() / f"telemetry-{machine}-{time.strftime('%Y%m%dT%H%M%S')}.csv"
    with Recorder(command, log):
        got = J.bench(chosen, model, client=client, machine=machine,
                      results=_data() / "results.jsonl", gate=gate, engine=engine,
                      deadline=_until(until) if until else None,
                      log=lambda line: print(f"{time.strftime('%H:%M:%S')} {line}", flush=True))
    typer.echo(f"{got} answers recorded")
    if table := write_report(log):
        typer.echo(f"\nMachine load while this ran ({log}):\n{table}")


@app.command()
def verdicts() -> None:
    """Pick the winner for each job; `do` follows these from then on."""
    found = J.verdicts(_jobs(), _rows("results.jsonl"), _json(_data() / "machines.json"))
    persist.atomic_write_text(_data() / "verdicts.json", json.dumps(found, indent=1))
    for name, v in sorted(found.items()):
        typer.echo(f"{name.ljust(24)} {v['verdict']:17} {v['heldback'][0]}/{v['heldback'][1]}  "
                   f"{v['model']} [{v['variant']}] on {v['machine']}")


@app.command("export-training")
def export_training() -> None:
    """Write practice cases as fine-tuning data (private; held-back cases are left out)."""
    rows = J.training_rows(_jobs())
    persist.write_jsonl_objects(_data() / "training.jsonl", rows)
    typer.echo(f"{len(rows)} examples in {_data() / 'training.jsonl'}")


@app.command()
def report() -> None:
    """Write the private HTML report (with your notes.md, if present)."""
    notes = _data() / "notes.md"
    page = jobs_report.render(
        _jobs(), _rows("results.jsonl"), _json(_data() / "verdicts.json"), _rows("calls.jsonl"),
        notes.read_text(encoding="utf-8") if notes.is_file() else "")
    persist.atomic_write_text(_data() / "report.html", page)
    typer.echo(str(_data() / "report.html"))


def do(
    job: str = typer.Argument(..., help="Job name (see `jobs list`)"),
    file: Path | None = typer.Option(None, "--file", help="Input file; default is stdin"),
    allow_draft: bool = typer.Option(False, help="Also run jobs rated 'draft'; check the answer"),
) -> None:
    """Do a job with the local model that proved it can.

    Exit 0: the answer is on stdout. Anything else: do the job yourself
    (3 not proven, 4 answer in the wrong shape, 5 computer unreachable).
    """
    def refuse(code: int, why: str) -> None:
        typer.echo(f"do {job}: {why}", err=True)
        raise typer.Exit(code)

    spec = _jobs().get(job)
    v = _json(_data() / "verdicts.json").get(job)
    if spec is None or v is None:
        refuse(NOT_PROVEN, "no verdict for this job")
        return
    if v["verdict"] != "local" and not (allow_draft and v["verdict"] == "draft"):
        refuse(NOT_PROVEN, f"rated '{v['verdict']}'")
    variant = spec.variants.get(v["variant"])
    if variant is None or J.prompt_hash(spec, variant) != v["prompt_hash"]:
        refuse(NOT_PROVEN, "the prompt changed since it was judged; bench it again")
        return
    if v.get("cases_hash") != J.cases_hash(spec):
        refuse(NOT_PROVEN, "the cases changed since it was judged; bench it again")
    text = file.read_text(encoding="utf-8") if file else sys.stdin.read()
    private = J.local_only(job)
    if private and not J.is_loopback(v["url"]):
        refuse(NOT_PROVEN, "judged away from this machine; bench it on a loopback address")
    client = OpenAIClient(v["url"], timeout=180.0, trust_env=not private)
    server = J.ENGINES[v.get("engine", "lmstudio")]

    def context_matches(unknown_ok: bool) -> None:
        got = server.context(client, v["model"]) if private else None
        if private and got != v.get("context") and not (unknown_ok and got is None):
            refuse(NOT_PROVEN, f"judged at context {v.get('context')}; load {v['model']} "
                               f"with that context (the server says {got})")

    context_matches(unknown_ok=True)  # nothing is sent to a model loaded the wrong way
    try:
        reply = J.ask(client, spec, variant, v["model"], text)
    except errors.LLMBenchError as exc:
        refuse(UNREACHABLE, str(exc))
        return
    context_matches(unknown_ok=False)  # the request itself may have loaded the model
    answer = None if reply.truncated else J.usable(spec, reply.text)
    persist.append_jsonl(_data() / "calls.jsonl", {
        "job": job, "model": v["model"], "machine": v["machine"], "ok": answer is not None,
        "at": J._now(), "latency_s": round(reply.latency_s, 3),
        "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens})
    if answer is None:
        refuse(BAD_ANSWER, "the reply was cut off or in the wrong shape")
        return
    typer.echo(answer)
