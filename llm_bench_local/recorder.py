"""Record what the inference box is doing for as long as a run lasts.

The box says how to sample itself: a command (from your private config) that
prints CSV rows until it is stopped, such as ``scripts/telemetry.ps1`` run
locally or over SSH. This module only saves those rows and boils them down per
model. It never gets in the way of a run: no command, or one that fails, means
no telemetry and a warning.
"""
from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path

NO_MODEL = "(no model loaded)"


class Recorder:
    """Save a sampling command's output to ``path`` while the block runs."""

    def __init__(self, command: list[str], path: Path) -> None:
        self.command = command
        self.path = path
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Recorder:
        if not self.command:
            return self
        try:
            with self.path.open("ab") as out:
                self._proc = subprocess.Popen(
                    self.command, stdin=subprocess.DEVNULL, stdout=out,
                    stderr=subprocess.DEVNULL)
        except OSError as exc:
            print(f"warning: telemetry not recorded: {type(exc).__name__}")
        return self

    def __exit__(self, *exc: object) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is not None and proc.returncode != 0:
            print(f"warning: telemetry command stopped early (exit {proc.returncode})")
            return
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@dataclass(frozen=True)
class ModelLoad:
    """Peaks for one model, except power, which is the average."""

    model: str
    samples: int
    gpu_temp_c: float | None
    cpu_temp_c: float | None
    gpu_fan_pct: float | None
    cpu_fan_pct: float | None
    vram_gb: float | None
    ram_gb: float | None
    gpu_power_w: float | None


def _number(text: str | None) -> float | None:
    try:
        return float(text) if text else None
    except ValueError:
        return None


def summarize(path: Path) -> list[ModelLoad]:
    """One row per loaded model, in the order first seen."""
    if not path.is_file():
        return []
    header: list[str] = []
    by_model: dict[str, list[dict[str, str]]] = {}
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.reader(handle):
            if row[:1] == ["time"]:
                header = row
            elif header and len(row) == len(header):
                values = dict(zip(header, row, strict=True))
                by_model.setdefault(values.get("model") or NO_MODEL, []).append(values)

    out = []
    for model, rows in by_model.items():
        def numbers(column: str, rows: list[dict[str, str]] = rows) -> list[float]:
            return [n for r in rows if (n := _number(r.get(column))) is not None]

        def peak(column: str, per: float = 1.0) -> float | None:
            found = numbers(column)
            return round(max(found) / per, 1) if found else None

        power = numbers("gpu_power_w")
        out.append(ModelLoad(
            model=model, samples=len(rows),
            gpu_temp_c=peak("gpu_temp_c"), cpu_temp_c=peak("cpu_temp_c"),
            gpu_fan_pct=peak("gpu_fan_pct"), cpu_fan_pct=peak("cpu_fan_pct"),
            vram_gb=peak("vram_used_mb", 1024), ram_gb=peak("ram_used_gb"),
            gpu_power_w=round(sum(power) / len(power)) if power else None))
    return out


def format_summary(rows: list[ModelLoad]) -> str:
    """A markdown table, or nothing when there is nothing to show."""
    if not rows:
        return ""

    def show(value: float | None, unit: str) -> str:
        return "—" if value is None else f"{value:g}{unit}"

    def heat(c: float | None) -> str:
        return "—" if c is None else f"{c * 9 / 5 + 32:.0f}°F ({c:.0f}°C)"

    header = ("| Model | GPU peak | CPU peak | GPU fan | CPU fan | VRAM peak | RAM peak "
              "| GPU power avg | Samples |")
    lines = [header, "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([
            r.model, heat(r.gpu_temp_c), heat(r.cpu_temp_c), show(r.gpu_fan_pct, "%"),
            show(r.cpu_fan_pct, "%"), show(r.vram_gb, " GB"), show(r.ram_gb, " GB"),
            show(r.gpu_power_w, " W"), str(r.samples)]) + " |")
    return "\n".join(lines)


def write_report(log: Path) -> str:
    """Save the per-model table next to the samples and return it."""
    text = format_summary(summarize(log))
    if text:
        log.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    return text
