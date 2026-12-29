#!/usr/bin/env python
"""How a loaded model holds up when several requests arrive at once.

    python scripts/stress_parallel.py http://localhost:1234 <instance id> 1 4 8

Load the model first with that many parallel slots. Prints, per level: requests
that failed, tokens per second across all of them, and the slowest reply.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from llm_bench_local import errors
from llm_bench_local.client import OpenAIClient

PROMPT = "Explain, in about 150 words, how request {n} of a queue gets its turn."


def level(url: str, model: str, width: int, requests: int = 16) -> dict:
    def one(n: int):
        client = OpenAIClient(url, timeout=300.0, reasoning_effort="none")
        try:
            return client.chat(model, PROMPT.format(n=n), max_tokens=250)
        except errors.LLMBenchError:
            return None
        finally:
            client.close()

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=width) as pool:
        replies = list(pool.map(one, range(requests)))
    wall = time.perf_counter() - start
    good = [r for r in replies if r is not None]
    return {
        "parallel": width, "requests": requests, "failed": requests - len(good),
        "tokens_per_s": round(sum(r.completion_tokens or 0 for r in good) / wall, 1),
        "slowest_s": round(max((r.latency_s for r in good), default=0.0), 2),
        "wall_s": round(wall, 1),
    }


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    url, model, *widths = argv
    for width in widths:
        print(json.dumps(level(url, model, int(width))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
