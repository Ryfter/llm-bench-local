from __future__ import annotations

import sys
import time

from llm_bench_local.config import Box
from llm_bench_local.recorder import Recorder, format_summary, summarize

HEAD = ("time,model,gpu_temp_c,gpu_util_pct,vram_used_mb,gpu_power_w,gpu_fan_pct,"
        "cpu_load_pct,ram_used_gb,cpu_temp_c,cpu_fan_pct")


def write(path, *rows):
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_summary_takes_peaks_and_means_per_model(tmp_path):
    log = write(tmp_path / "t.csv", HEAD,
                "1,qwen,50,10,2048,100,30,5,20.0,60,50",
                "2,qwen,70,90,4096,300,40,7,22.5,80,70",
                "3,gemma,40,5,1024,50,20,3,18.0,55,40")
    rows = {s.model: s for s in summarize(log)}
    qwen = rows["qwen"]
    assert (qwen.samples, qwen.gpu_temp_c, qwen.cpu_temp_c) == (2, 70, 80)
    assert (qwen.vram_gb, qwen.ram_gb, qwen.gpu_power_w) == (4.0, 22.5, 200)
    assert (qwen.gpu_fan_pct, qwen.cpu_fan_pct) == (40, 70)
    assert rows["gemma"].samples == 1


def test_summary_survives_blanks_resumed_headers_and_half_lines(tmp_path):
    log = write(tmp_path / "t.csv", HEAD, "1,,50,1,1024,,30,1,10,,", HEAD,
                "2,qwen,60,1,1024,90,30,1,11,65,55", "3,qwen,7")
    rows = {s.model: s for s in summarize(log)}
    assert rows["(no model loaded)"].cpu_temp_c is None
    assert rows["qwen"].samples == 1


def test_summary_of_a_missing_file_is_empty(tmp_path):
    assert summarize(tmp_path / "none.csv") == []
    assert format_summary([]) == ""


def test_format_shows_fahrenheit_and_a_dash_for_what_was_not_read(tmp_path):
    log = write(tmp_path / "t.csv", HEAD, "1,qwen,45,10,2048,100,30,5,20.0,,")
    text = format_summary(summarize(log))
    assert "113°F (45°C)" in text
    assert "| — |" in text


def test_recorder_saves_what_the_command_prints_and_stops_it(tmp_path):
    script = ("import time\n"
              f"print({HEAD!r}, flush=True)\n"
              "print('1,qwen,45,10,2048,100,30,5,20.0,60,50', flush=True)\n"
              "time.sleep(60)\n")
    log = tmp_path / "t.csv"
    started = time.monotonic()
    with Recorder([sys.executable, "-c", script], log):
        while not log.exists() or "qwen" not in log.read_text(encoding="utf-8"):
            assert time.monotonic() - started < 20
            time.sleep(0.05)
    assert time.monotonic() - started < 30
    assert summarize(log)[0].model == "qwen"


def test_recorder_that_cannot_start_does_not_stop_the_run(tmp_path, capsys):
    ran = False
    with Recorder(["no-such-program-anywhere"], tmp_path / "t.csv"):
        ran = True
    assert ran
    assert "telemetry" in capsys.readouterr().out


def test_recorder_with_no_command_does_nothing(tmp_path):
    with Recorder([], tmp_path / "t.csv"):
        pass
    assert not (tmp_path / "t.csv").exists()


def test_a_box_may_name_its_telemetry_command():
    box = Box(id="b", hardware="desktop", vram_gb=32)
    assert box.telemetry_command == []
    assert Box(id="b", hardware="d", vram_gb=1, telemetry_command=["x"]).telemetry_command == ["x"]
