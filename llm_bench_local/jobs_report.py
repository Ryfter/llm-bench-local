"""The jobs report: one self-contained HTML page. It quotes replies, so it stays private."""
from __future__ import annotations

from html import escape
from statistics import mean

from llm_bench_local import jobs as J

_CSS = """
:root{--bg:#fff;--card:#f6f7f8;--ink:#191919;--mute:#666;--line:#e3e3e3;--s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--card:#232323;--ink:#efefef;--mute:#9c9c9c;--line:#383838;--s1:#338ced;--s2:#e76624}}
body{background:var(--bg);color:var(--ink);font: 15px/1.5 system-ui,sans-serif;max-width: 1100px;margin:auto;padding: 24px}
h2{margin-top: 36px}.mute{color:var(--mute)}.tiles{display:flex;gap: 12px;flex-wrap:wrap}
.tile{background:var(--card);border-radius: 10px;padding: 14px 20px;min-width: 150px}.tile b{display:block;font-size: 30px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width: 100%}th,td{border-bottom: 1px solid var(--line);padding: 6px 10px;text-align:left;vertical-align:top}
td.heat{text-align:center;border: 2px solid var(--bg);min-width: 74px}.track{background:var(--card);border-radius: 4px;width: 340px;max-width: 50vw}
.bar{height: 12px;border-radius: 0 4px 4px 0;background:var(--s1)}.bar.b{background:var(--s2)}
"""
_ICON = {"local": "✅ local takes it", "draft": "✍️ local drafts, check it",
         "frontier": "⛔ keep on frontier", "not-enough-cases": "… too few cases"}


def _pct(pair: list[int]) -> float:
    return pair[0] / pair[1] if pair[1] else 0.0


def _bar(share: float, label: str, second: bool = False) -> str:
    return (f'<tr><td>{escape(label)}</td><td><div class="track"><div class="bar{" b" if second else ""}" '
            f'style="width: {share * 100:.0f}%"></div></div></td>')


def _table(head: list[str], body: list[str]) -> str:
    return ('<div class="scroll"><table><tr>' + "".join(f"<th>{escape(h)}</th>" for h in head)
            + "</tr>" + "".join(body) + "</table></div>")


def render(jobs: dict[str, J.Job], rows: list[dict], verdicts: dict[str, dict],
           calls: list[dict], notes: str = "") -> str:
    # Finished runs only, grouped as the verdicts are, so averages compare like with like.
    full = J.finished(jobs, J.tally(jobs, rows))
    share = {k: _pct([t["practice"][0] + t["heldback"][0], len(jobs[k.job].cases)])
             for k, t in full.items()}
    # A verdict is shown only while the answers it was made from are still current.
    live: dict[str, J.Run] = {}
    for name, v in verdicts.items():
        if J.is_current(jobs.get(name), v):
            run = J.Run(name, v["machine"], v["model"], v["variant"], v["url"], v["engine"],
                        v["effective_context"])
            if run in full:
                live[name] = run
    counts = {v: sum(verdicts[n]["verdict"] == v for n in live) for v in _ICON}
    # One machine label can have been measured through several servers or addresses.
    servers = sorted({(k.machine, k.engine, k.url) for k in full})
    where: dict[tuple[str, str, str], str] = {}
    for machine, engine, url in servers:
        same = [s for s in servers if s[:2] == (machine, engine)]
        number = f", address {same.index((machine, engine, url)) + 1}" if len(same) > 1 else ""
        where[(machine, engine, url)] = f"{machine} ({engine}{number})"
    tokens = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in calls)
    out = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Local jobs report</title><style>{_CSS}</style>",
           "<h1>What your computers can take off the frontier models</h1>",
           '<p class="mute">Private: quotes your own work. Do not publish.</p><div class="tiles">']
    for label, value in (("jobs handed to local", counts["local"]), ("draft only", counts["draft"]),
                         ("stay on frontier", counts["frontier"]), ("real calls done locally", len(calls)),
                         ("tokens kept local", f"{tokens:,}")):
        out.append(f'<div class="tile"><b>{value}</b>{label}</div>')
    out.append("</div>")
    if notes:
        out.append("<h2>Why</h2>" + "".join(f"<p>{escape(p)}</p>" for p in notes.split("\n\n")))

    out.append("<h2>Verdicts</h2><p class='mute'>Judged on cases that played no part in picking the winner. "
               "“Guessing” is what you score by always giving the commonest answer.</p>")
    body = []
    for name, v in sorted(verdicts.items()):
        if name not in live:
            body.append(f"<tr><td><b>{escape(name)}</b></td><td>out of date: bench it again</td>"
                        "<td colspan=4 class=mute>The job or its results changed since this "
                        "verdict.</td></tr>")
            continue
        plain = share.get(live[name]._replace(variant="plain"))
        chosen = share[live[name]]
        why = [f"best of {v['options_tried']} model and prompt pairs on practice cases",
               f"prompt “{v['variant']}”"
               + (f" ({(chosen - plain) * 100:+.0f} points over plain)" if plain is not None and v["variant"] != "plain" else "")]
        body.append(f"<tr><td><b>{escape(name)}</b><br><span class=mute>{escape(jobs[name].about)}</span></td>"
                    f"<td>{_ICON[v['verdict']]}</td><td>{escape(v['model'])}<br><span class=mute>{escape(v['machine'])}</span></td>"
                    f"<td>{v['heldback'][0]}/{v['heldback'][1]}"
                    + (f"<br><span class=mute>guessing {v['guess_rate']:.0%}</span>" if v["guess_rate"] else "")
                    + f"</td><td>{v['latency_s']:.1f}s</td><td>{escape('; '.join(why))}</td></tr>")
    out.append(_table(["Job", "Verdict", "Model", "Held-back", "Per answer", "Why"], body))

    for server in servers:
        here = {k: s for k, s in share.items() if (k.machine, k.engine, k.url) == server}
        models = sorted({k.model for k in here})
        out.append(f"<h2>Who is good at what — {escape(where[server])}</h2><p class=mute>Share of all cases passed, best prompt. Darker is better.</p>")
        body = []
        for name in sorted(jobs):
            cells = [f"<td><b>{escape(name)}</b></td>"]
            for model in models:
                got = [s for k, s in here.items() if (k.job, k.model) == (name, model)]
                if not got:
                    cells.append("<td class=heat>–</td>")
                    continue
                best = max(got)
                cells.append(f'<td class="heat" style="background:color-mix(in srgb,var(--s1) {best * 100:.0f}%,var(--card));'
                             f'color:{"#fff" if best > 0.55 else "var(--ink)"}">{best:.0%}</td>')
            body.append("<tr>" + "".join(cells) + "</tr>")
        out.append(_table(["Job", *models], body))

    out.append("<h2>How to talk to small models</h2><p class=mute>Average pass rate by prompt style, over the jobs and models that ran every style.</p>")
    by_style: dict[str, list[float]] = {}
    for k, s in share.items():
        by_style.setdefault(k.variant, []).append(s)
    out.append(_table(["Prompt style", "", "Pass rate", "Runs"], [
        _bar(mean(v), name) + f"<td>{mean(v):.0%}</td><td>{len(v)}</td></tr>"
        for name, v in sorted(by_style.items(), key=lambda kv: -mean(kv[1]))]))

    out.append("<h2>Speed</h2><p class=mute>Typical seconds per answer. Orange is the Mac.</p>")
    speed: dict[tuple[str, tuple[str, str, str]], list[float]] = {}
    for k, t in full.items():
        speed.setdefault((k.model, (k.machine, k.engine, k.url)), []).append(t["latency"])
    slowest = max((mean(v) for v in speed.values()), default=1) or 1
    out.append(_table(["Model", "", "Seconds"], [
        _bar(mean(v) / slowest, f"{model} — {where[server]}", server[0].startswith("mac"))
        + f"<td>{mean(v):.2f}</td></tr>"
        for (model, server), v in sorted(speed.items(), key=lambda kv: mean(kv[1]))]))

    out.append("<h2>Where they fail</h2>")
    for name, run in sorted(live.items()):
        failed = full[run]["failed"]
        if not failed:
            continue
        inputs = {c.id: c for c in jobs[name].cases}
        out.append(f"<details><summary>{escape(name)}: {len(failed)} missed by the winner</summary>"
                   + _table(["Input", "Wanted", "Got"], [
                       f"<tr><td>{escape(inputs[c].input[:200])}</td><td>{escape(str(inputs[c].expect))}</td><td>{escape(r)}</td></tr>"
                       for c, r in failed[:5]]) + "</details>")
    return "".join(out)
