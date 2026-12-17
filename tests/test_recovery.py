import json
import os
import signal
import subprocess
import sys
import time

from agent_regression.history import History, writer

LIMITED = """
from pathlib import Path
task = json.loads(input())
state = Path(os.environ['STATE_FILE'])
if task['id']=='limit' and not state.exists():
    state.touch()
    print(json.dumps({"type":"error","code":"rate_limited","cost":0.02, "retry_after":0}))
else:
    print(json.dumps({"type":"final","output":"ok","cost":0.1}))
"""


def test_retry_retains_all_costs(cli, agent, dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "flag"))
    script = agent(LIMITED)
    data = dataset({"id": "limit", "question": "Q", "answers": ["ok"]})
    out = tmp_path / "run"
    r = cli("run", script, "--benchmark", data, "--out", out)
    assert r["accuracy"] == 1 and r["attempt_statuses"] == {"rate_limited": 1, "correct": 1}
    assert round(r["reported"]["total_cost_usd"], 3) == 0.12
    cases = cli("show", out, "--task", "limit")
    assert [c["score"] for c in cases] == [None, 1]
    assert cases[0]["correct"] is None and cases[0]["attempt_id"] != cases[1]["attempt_id"]


def test_pending_has_no_final_score_and_resume_skips_success(
    cli, agent, dataset, tmp_path, monkeypatch
):
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "flag"))
    script = agent(LIMITED)
    data = dataset(
        {"id": "ready", "question": "ready", "answers": ["ok"]},
        {"id": "limit", "question": "blocked", "answers": ["ok"]},
    )
    out = tmp_path / "run"
    r = cli("run", script, "--benchmark", data, "--out", out, "--retries", 0, code=1)
    assert r["status"] == "incomplete" and r["accuracy"] is None and r["pending"] == 1
    assert cli("compare", out, out)["delta"] is None
    saved = data.read_bytes()
    data.write_bytes(saved.replace(b"ready", b"changed"))
    assert "changed" in cli("resume", out, code=2)
    data.write_bytes(saved)
    with writer(out):
        assert "active writer" in cli("resume", out, code=2)
    r = cli("resume", out)
    assert (r["accepted"], r["attempts"], r["accuracy"]) == (2, 3, 1)
    assert len(cli("show", out, "--task", "ready")) == 1
    assert r["reported"]["total_cost_usd"] == 0.22


def test_torn_tail_uses_durable_trace_and_regenerates_summary(cli, agent, dataset, tmp_path):
    manifest = agent('print(json.dumps({"type":"final","output":"ok"}))')
    data = dataset({"id": "x", "question": "Q", "answers": ["ok"]})
    out = tmp_path / "run"
    complete = cli("run", manifest, "--benchmark", data, "--out", out)
    prior = (out / "trials.jsonl").read_bytes()
    (out / "trials.jsonl").write_bytes(prior[:14])
    (out / "summary.json").unlink()
    (manifest.parent / "script.py").unlink()
    assert cli("resume", out) == complete
    assert (out / "trials.jsonl").read_bytes() == prior
    assert cli("report", out) == complete
    assert cli("show", out, "--task", "x")[0]["events"] is None
    (out / "trials.jsonl").write_bytes(prior + prior)
    assert "duplicate" in cli("report", out, code=2)


def test_incomplete_tail_without_trace_and_changed_agent(cli, agent, dataset, tmp_path):
    manifest = agent('print(json.dumps({"type":"final","output":"ok"}))')
    data = dataset({"id": "x", "question": "Q", "answers": ["ok"]})
    out = tmp_path / "run"
    cli("run", manifest, "--benchmark", data, "--out", out)
    (out / "trials.jsonl").write_bytes(b'{"attempt_id":')
    (out / "traces/00000001.json").unlink()
    script = manifest.parent / "script.py"
    original = script.read_bytes()
    script.write_bytes(original + b"\n")
    assert "changed" in cli("resume", out, code=2)
    script.write_bytes(original)
    assert cli("resume", out)["accuracy"] == 1
    path = out / "manifest.json"
    info = json.loads(path.read_bytes())
    info["repeats"] = 2
    path.write_text(json.dumps(info))
    assert "checksum" in cli("resume", out, code=2)


def test_real_interrupt_then_resume(cli, agent, dataset, tmp_path, monkeypatch):
    script = agent("""
from pathlib import Path
import time
req=json.loads(input())
if req["id"]=="two":
    marker=Path(os.environ["MARKER"])
    if not marker.exists():
        marker.touch()
        time.sleep(30)
print(json.dumps({"type":"final","output":"ok"}))
""")
    data = dataset(
        *({"id": k, "question": "Q", "answers": ["ok"]} for k in ("one", "two", "three"))
    )
    out = tmp_path / "run"
    marker = tmp_path / "started"
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "agent_regression",
            "run",
            str(script),
            "--benchmark",
            str(data),
            "--out",
            str(out),
        ],
        env={**os.environ, "MARKER": str(marker)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        deadline = time.monotonic() + 6
        while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not marker.exists():
            proc.kill()
            raise AssertionError(proc.communicate())
        proc.send_signal(signal.SIGINT)
        assert proc.wait(4) == 130
    r = cli("report", out)
    assert r["accepted"] == 1 and r["pending"] == 2 and r["accuracy"] is None
    monkeypatch.setenv("MARKER", str(marker))
    r = cli("resume", out)
    assert r["accuracy"] == 1 and r["accepted"] == 3 and r["attempts"] == 4
    assert len(cli("show", out, "--task", "one")) == 1


def test_grader_recovery_reuses_saved_output(cli, agent, dataset, tmp_path, monkeypatch):
    from agent_regression.grading import Grader

    marker = tmp_path / "calls"
    monkeypatch.setenv("CALLS", str(marker))
    adapter = agent("""
with open(os.environ['CALLS'], 'a') as calls:
    calls.write('x')
print(json.dumps({"type":"final","output":"ok","cost":0.01}))
""")
    source = dataset({"id": "q", "question": "Q", "answers": ["ok"]})
    out = tmp_path / "run"

    def unavailable(*args):
        raise ValueError("grading unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(Grader, "grade", unavailable)
        first = cli("run", adapter, "--benchmark", source, "--out", out, code=1)
        assert first["pending"] == 1 and first["attempt_statuses"] == {"grader_error": 1}

    def interrupted(*args):
        raise OSError("index update interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(History, "_refresh_index", interrupted)
        assert "interrupted" in cli("resume", out, code=2)
    second = cli("resume", out)
    assert json.loads((out / "trials.jsonl").read_text())["status"] == "correct"
    assert marker.read_text() == "x"
    assert second["accuracy"] == 1 and second["reported"]["total_cost_usd"] == 0.01
    assert cli("report", out) == second
    assert cli("show", out, "--task", "q")[0]["grade"]["correct"]


def test_missing_trace_metadata_fails_cleanly(cli, agent, dataset, tmp_path):
    manifest = agent('print(json.dumps({"type":"final","output":"yes"}))')
    file = dataset({"id": "a", "question": "Q", "answers": ["yes"]})
    cli("run", manifest, "--benchmark", file, "--out", tmp_path / "a")
    trace = tmp_path / "a/traces/00000001.json"
    data = json.loads(trace.read_text())
    del data["input"]["question"]
    trace.write_text(json.dumps(data))
    assert "trace" in cli("show", tmp_path / "a", "--task", "a", code=2)
