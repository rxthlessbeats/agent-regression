import json

import pytest

from agent_regression.benchmarks import Dataset, load_benchmark
from agent_regression.grading import Grader


@pytest.mark.parametrize(
    ("rule", "output", "gold", "correct"),
    [
        ("numeric", "2 × 2 = 4.0", ["4"], True),
        ("numeric", "Total: -1,000.50", ["-1000.5"], True),
        ("numeric", "1.000001", ["1"], True),
        ("numeric", "1.0000011", ["1"], False),
        ("numeric", "Result: 1e-5", ["0.00001"], True),
        ("numeric", "Result: 1e-5", ["-5"], False),
        ("numeric", "-2.5E+3", ["-2500"], True),
        ("numeric", "1e999999999999999999999", ["1"], False),
        ("numeric", "a final answer", ["1"], False),
        ("numeric", "3, not 4", ["1", "4"], True),
        ("gsm8k-original", "4.0", ["#### 4"], False),
        ("gsm8k-original", "#### 4.0", ["#### 4"], False),
        ("gsm8k-original", "#### 1,234 and #### 5", ["#### 1234"], True),
        ("text", "  NYC \n", ["New York", "NYC"], True),
        ("text", "nyc", ["NYC"], False),
    ],
)
def test_grading(rule, output, gold, correct):
    assert Grader(name=rule).grade(output, gold)["correct"] is correct


def test_small_json_decimal_does_not_become_its_exponent(cli, agent, dataset, tmp_path):
    data = dataset({"id": "q", "question": "Tiny?", "answers": [0.00001]})
    for i, (output, expected) in enumerate([("-5", 0), ("0.00001", 1)]):
        script = agent(f'print(json.dumps({{"type": "final", "output": "{output}"}}))')
        report = cli(
            "run", script, "--benchmark", data, "--grader", "numeric", "--out", tmp_path / str(i)
        )
        assert report["accuracy"] == expected


def test_dataset_hard_link_is_not_an_attachment(cli, agent, dataset, tmp_path):
    data = dataset({"id": "q", "question": "Q", "answers": ["secret"], "files": ["copy.txt"]})
    (tmp_path / "copy.txt").hardlink_to(data)
    out = tmp_path / "out"
    assert "attachment" in cli("run", agent("pass"), "--benchmark", data, "--out", out, code=2)
    assert not out.exists()


def test_order_independent_comparison_and_stable_sample(cli, dataset, agent, tmp_path):
    source = agent('print(json.dumps({"type":"final","output":"1"}))')
    rows = [{"id": str(i), "question": f"Q{i}", "answers": [i]} for i in range(6)]
    path = dataset(*rows)
    options = ("run", source, "--benchmark", path, "--grader", "numeric")
    selection = Dataset(name=str(path), grader=Grader(name="numeric"), sample=3)
    first = load_benchmark(selection)
    cli(*options, "--out", tmp_path / "a")
    dataset(*reversed(rows))
    second = load_benchmark(selection)
    assert len(first.tasks) == 3 and list(first.tasks) == list(second.tasks)
    assert first.selection_hash() == second.selection_hash()
    cli(*options, "--out", tmp_path / "b")
    assert cli("compare", tmp_path / "a", tmp_path / "b")["delta"]["accuracy_pp"] == 0
    for name, extra in (
        ("repeat", ["--repeats", 2]),
        ("tolerance", ["--tolerance", 0.2]),
        ("selection", ["--sample", 2]),
    ):
        cli(*options, *extra, "--out", tmp_path / name)
        assert cli("compare", tmp_path / "a", tmp_path / name)["delta"] is None
    rows[0]["answers"] = [123]
    dataset(*rows)
    cli(*options, "--out", tmp_path / "changed")
    assert cli("compare", tmp_path / "a", tmp_path / "changed")["delta"] is None


def test_no_implicit_download_and_pins(cli, agent, dataset, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def forbidden(*a, **kw):
        pytest.fail("unexpected network call")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    adapter = agent('raise AssertionError("unexpected execution")')
    wrong = dataset({"question": "Q", "answer": "#### 1"})
    for name in ("gsm8k/test", "gsm8k/aflow-test"):
        assert "prepare" in cli(
            "run", adapter, "--benchmark", name, "--out", tmp_path / "run", code=2
        )
        assert "SHA-256" in cli("prepare", name, "--source", wrong, code=2)


def test_masks_sensitive_values_at_rest(cli, agent, dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "clip-test-secret-456")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-test-secret-123")
    script = agent("""
print(json.dumps({"type":"event", "kind":"debug","nested":{"authorization":"private value"}}))
print(json.dumps({"type":"final","output":"ok"}))
print(os.environ["MY_API_KEY"],file=sys.stderr)
print(os.environ["AWS_SECRET_ACCESS_KEY"],file=sys.stderr)
print("Bearer generated-secret",file=sys.stderr)
""")
    data = dataset({"id": "x", "question": "Q", "answers": ["ok"]})
    out = tmp_path / "run"
    cli("run", script, "--benchmark", data, "--out", out)
    trace = json.dumps(cli("show", out, "--task", "x"))
    assert "redacted" in trace
    for secret in (
        "clip-test-secret-456",
        "aws-test-secret-123",
        "private value",
        "generated-secret",
    ):
        assert all(secret not in f.read_text() for f in out.rglob("*") if f.is_file())
    assert "credentials" in cli("check", agent("pass", model="aws-test-secret-123"), code=2)
