import json

import pytest
from conftest import ROOT

from agent_regression.cli import main


def test_offline_session(cli, tmp_path, capsys, monkeypatch):
    base = tmp_path / "base"
    new = tmp_path / "new"
    a, b = (ROOT / f"examples/{kind}/agent.yaml" for kind in ["base", "new"])
    monkeypatch.chdir(tmp_path)
    assert cli("check", a)["name"] == "base"
    left = cli("run", a, "--benchmark", "demo", "--out", base)
    right = cli("run", b, "--benchmark", "demo", "--out", new, "--jobs", 4)
    assert (left["accuracy"], right["accuracy"]) == (0.7, 0.8)
    assert right["reported"]["total_cost_usd"] is None
    assert right["measured"]["peak_jobs"] == 4
    assert "already exists" in cli("run", a, "--benchmark", "demo", "--out", new, code=2)
    paired = cli("compare", base, new)
    assert paired["delta"]["accuracy_pp"] == 10
    assert paired["delta"]["fixed"] == ["02", "07"]
    assert paired["delta"]["regressed"] == ["04"]
    assert paired["delta"]["both_missed"] == ["09"]
    assert "different declared jobs" in paired["resource_notes"]
    old = (new / "trials.jsonl").read_bytes()
    case = cli("show", new, "--task", "04")[0]
    assert case["events"][-1]["result"] == 9 and case["output"] == "10"
    assert case["grade"]["expected"] == ["9"]
    single = cli("rerun", new, "--task", "04", "--out", "again")
    assert single["run_id"] != right["run_id"] and single["parent_run_id"] == right["run_id"]
    assert single["tasks"] == {"04": 0}
    assert (new / "trials.jsonl").read_bytes() == old
    (new / "summary.json").unlink()
    assert cli("report", new) == right == json.loads((new / "summary.json").read_bytes())
    assert cli("resume", new) == right
    assert cli("compare", base, new) == paired
    assert main(["export", str(new), "--format", "jsonl"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 10 and case in rows
    assert all(r["schema_version"] == 1 and r["grader"]["name"] == "numeric" for r in rows)


def test_matching_inputs_across_csv_jsonl(cli, tmp_path):
    examples = ROOT / "examples"
    common = ("run", examples / "base/agent.yaml", "--benchmark")
    a = cli(*common, examples / "custom/tasks.jsonl", "--out", tmp_path / "a")
    b = cli(
        *common,
        examples / "custom/tasks.csv",
        "--out",
        tmp_path / "b",
        "--id-column",
        "key",
        "--question-column",
        "prompt",
        "--files-column",
        "attachment",
        "--answer-column",
        "primary",
        "--answer-column",
        "alternative",
    )
    assert a["accuracy"] == b["accuracy"] == 1
    assert cli("compare", tmp_path / "a", tmp_path / "b")["delta"]["accuracy_pp"] == 0


def test_parallel_repeats_and_self_report(cli, agent, dataset, tmp_path):
    manifest = agent(
        """
task = json.loads(input())
assert not {"answers", "answer", "references", "cot"} & task.keys()
print(json.dumps({"type":"final","output":str(task["seed"]%2),
                  "usage":{"input_tokens":3,"output_tokens":1},
                  "cost":0.125,"model":"self-reported"}))
""",
        model="declared",
    )
    data = dataset(
        {"id": "a", "question": "Q", "answers": ["0"]},
        {"id": "b", "question": "Q2", "answers": ["0", "1"]},
    )
    for jobs in (1, 4):
        result = cli(
            "run",
            manifest,
            "--benchmark",
            data,
            "--repeats",
            2,
            "--jobs",
            jobs,
            "--out",
            tmp_path / str(jobs),
        )
        assert result["tasks"] == {"a": 0.5, "b": 1}
        assert result["all_repeats_passed"] == 0.5 and result["accuracy"] == 0.75
        assert result["reported"]["total_cost_usd"] == 0.5
        assert result["reported"]["usage"] == {"input_tokens": 12, "output_tokens": 4}
        assert result["declared"]["model"] == "declared"
        assert result["reported"]["models"] == ["self-reported"]


def test_files_are_private_per_trial(cli, agent, dataset, tmp_path):
    payload = tmp_path / "private.txt"
    payload.write_bytes(b"raw bytes")
    manifest = agent("""
from pathlib import Path
task = json.loads(input())
assert not Path('custom.jsonl').exists()
if task['id']=="first":
    path=Path(task['files'][0])
    assert path.read_bytes()==b"raw bytes" and path.stat().st_mode & 0o222 == 0
else:
    assert not task['files'] and not Path('private.txt').exists()
assert not Path("scratch").exists()
Path("scratch").touch()
print(json.dumps({"type":"final","output":"OK"}))
""")
    data = dataset(
        {"id": "first", "question": "Q", "answers": ["OK"], "files": ["private.txt"]},
        {"id": "second", "question": "Q", "answers": ["OK"]},
    )
    out = tmp_path / "first"
    opts = ("run", manifest, "--benchmark", data)
    assert cli(*opts, "--out", out)["accuracy"] == 1
    payload.write_bytes(b"new bytes")
    cli(*opts, "--out", tmp_path / "second")
    assert cli("compare", out, tmp_path / "second")["delta"] is None
    assert "changed" in cli("rerun", out, "--task", "first", "--out", tmp_path / "third", code=2)


def test_timeout_counts_against_accuracy_and_keeps_missing_usage(cli, agent, tmp_path, capsys):
    adapter = agent("""
import time
n = int(json.loads(input())["id"])
if n == 10:
    time.sleep(10)
print(json.dumps({"type":"final","output":str(2*n+1 if n<9 else 0),
                  "usage":{"input_tokens":1},"cost":0.01}))
""")
    out = tmp_path / "run"
    report = cli("run", adapter, "--benchmark", "demo", "--out", out, "--timeout", 0.5)
    assert report["accuracy"] == 0.8 and report["timeout_rate"] == 0.1
    assert report["reported"]["known_cost_usd"] == 0.09
    assert report["reported"]["total_cost_usd"] is None
    missed = cli("show", out, "--task", "10")[0]
    assert missed["score"] == 0 and missed["correct"] is None
    assert main(["report", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Timeout rate   10.0%" in text and "Reported cost  unknown" in text
    assert "Reported usage {'input_tokens': 9}   (9/10 attempts)" in text


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "a", "question": "Q", "answers": []},
        {"id": "b", "question": "Q", "answers": [""]},
        {"id": "a", "question": "Q", "answers": ["A"]},
        {"id": "b", "question": "Q", "answers": ["A"], "files": ["../file"]},
        {"id": "b", "question": "Q", "answers": ["A"], "files": ["/tmp"]},
        {"id": "b", "question": "Q", "answers": ["A"], "files": ["link"]},
        {"id": "b", "question": "Q", "answers": ["A"], "files": ["missing"]},
        {"id": "b", "question": "Q", "answers": ["A"], "files": ["big"]},
        {"id": "b", "question": "Q", "answers": ["A"], "files": ["custom.jsonl"]},
    ],
)
def test_validate_entire_dataset_before_launch(cli, agent, dataset, tmp_path, bad):
    adapter = agent("raise SystemExit(1)")
    (tmp_path / "link").symlink_to(adapter)
    with (tmp_path / "big").open("wb") as big:
        big.truncate(32 * 1024 * 1024 + 1)
    data = dataset({"id": "a", "question": "Q", "answers": ["A"]}, bad)
    out = tmp_path / "out"
    assert cli("run", adapter, "--benchmark", data, "--sample", 1, "--out", out, code=2)
    assert not out.exists()


def test_fields_and_non_leaking_errors(cli, tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: a\nprotocol: unknown\ncommand: [python]\n")
    assert "protocol" in cli("check", path, code=2)
    path.write_text(
        "name: x\nprotocol: stdio-jsonl-v1\ncommand: [python, --api-key, do-not-print]\n"
    )
    assert "do-not-print" not in cli("check", path, code=2)
