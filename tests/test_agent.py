import fcntl
import sys
import time
from pathlib import Path
from threading import Event

import pytest
from conftest import ROOT

from agent_regression.agent import Agent, exchange
from agent_regression.grading import Grader


def invoke(tmp_path: Path, script: str, timeout=2.0):
    agent = Agent(name="script", protocol="stdio-jsonl-v1", command=[sys.executable, "-c", script])
    return exchange(agent, {"type": "start", "question": "2 + 2?"}, tmp_path, timeout, Event())


def test_grade_a_real_exchange(tmp_path):
    result = invoke(
        tmp_path,
        """
import json
assert json.loads(input()) == {"type": "start", "question": "2 + 2?"}
print(json.dumps({"type": "final", "output": "Answer 4.0"}))
""",
    )
    assert result.status == "completed"
    assert Grader(name="numeric").grade(result.terminal.output, ["4"])["correct"]


def test_timeout(tmp_path):
    assert invoke(tmp_path, "import time; time.sleep(30)", 0.1).status == "timeout"


def test_timeout_releases_descendant_holding_pipes(tmp_path):
    result = invoke(
        tmp_path,
        """
import fcntl, os, time
if os.fork() == 0:
    with open("lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        time.sleep(10)
""",
        0.5,
    )
    assert result.status == "timeout"
    with (tmp_path / "lock").open() as lock:
        # The grandchild can release its descriptors just after the leader exits.
        start = time.monotonic()
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert time.monotonic() - start < 2


@pytest.mark.parametrize(("status", "expected"), [(429, "rate_limited"), (400, "crash")])
def test_dmrl_adapter_only_retries_known_throttles(tmp_path, monkeypatch, status, expected):
    mock = tmp_path / "dmrl"
    mock.mkdir()
    (mock / "__init__.py").touch()
    (mock / "aflow.py").write_text("load_workflow = None\n")
    (mock / "models.py").write_text(f"""
def create_llm_instance(settings):
    async def executor(question):
        error = RuntimeError("provider error")
        error.status_code = {status}
        raise error
    return executor
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    adapter = Agent(
        name="dmrl",
        protocol="stdio-jsonl-v1",
        command=[sys.executable, str(ROOT / "examples/dmrl/adapter.py"), "--baseline"],
    )
    assert exchange(adapter, {"question": "Q"}, tmp_path, 3, Event()).status == expected


@pytest.mark.parametrize(
    ("script", "status"),
    [
        ("print('not JSON')", "invalid_output"),
        ("print('{}')", "invalid_output"),
        ("print('x' * 2000000)", "invalid_output"),
        ("""print('{"type":"final","output":"4"}'); raise SystemExit(2)""", "crash"),
        ("""for _ in range(2): print('{"type":"final","output":"4"}')""", "invalid_output"),
        ("""print('{"type":"error","code":"rate_limited"}')""", "rate_limited"),
    ],
)
def test_terminal_outcome(tmp_path, script, status):
    assert invoke(tmp_path, script).status == status


@pytest.mark.parametrize(
    "event",
    [
        '{"type":"event","kind":"trace","data":{"sample":[NaN]}}',
        '{"type":"event","kind":"trace","data":[1e999]}',
        '{"type":"event","kind":"tool_call","call_id":"open"}',
        '{"type":"event","kind":"tool_result","call_id":"unknown"}',
    ],
)
def test_invalid_events_cannot_complete_a_trial(tmp_path, event):
    script = "print(" + repr(event) + ")\n" + """print('{"type":"final","output":"4"}')"""
    assert invoke(tmp_path, script).status == "invalid_output"
