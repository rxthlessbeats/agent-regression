import json
import sys
from pathlib import Path

import pytest

from agent_regression.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(capsys):
    """The same argument parsing, dispatch and output as the installed console command."""

    def invoke(*args, code=0):
        actual = main([str(a) for a in args] + ["--format", "json"])
        output = capsys.readouterr()
        assert actual == code, output
        if code == 2:
            assert not output.out
            return output.err
        assert not output.err, output.err
        return json.loads(output.out)

    return invoke


@pytest.fixture
def agent(tmp_path):
    def create(source, **extra):
        directory = tmp_path / "adapter"
        directory.mkdir(exist_ok=True)
        (directory / "script.py").write_text("import json, sys, os\n" + source, encoding="utf-8")
        manifest = directory / "agent.yaml"
        manifest.write_text(
            json.dumps(
                {
                    "name": "test",
                    "protocol": "stdio-jsonl-v1",
                    "command": [sys.executable, "script.py"],
                    **extra,
                }
            )
        )
        return manifest

    return create


@pytest.fixture
def dataset(tmp_path):
    def write(*records):
        path = tmp_path / "custom.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    return write
