"""Durable attempts are the source of progress. A summary is always replaceable."""

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .agent import Agent, redact
from .benchmarks import Benchmark, Dataset, fingerprint


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    schema_version: Literal[1] = 1
    evaluator_version: str
    run_id: str = Field(default_factory=lambda: uuid4().hex)
    parent_run_id: str | None = None
    agent_path: Path
    agent: Agent
    agent_hash: str
    benchmark: Dataset
    source_hash: str
    task_hashes: dict[str, str] = Field(min_length=1)
    file_hashes: dict[str, str]
    selection_sha256: str
    seed: int = 0
    repeats: int = Field(default=1, ge=1)
    jobs: int = Field(default=1, ge=1)
    timeout: float = Field(default=60, gt=0)
    retries: int = Field(default=2, ge=0)

    @property
    def planned(self) -> int:
        return len(self.task_hashes) * self.repeats


_PENDING = {"rate_limited", "runner_error", "grader_error", "cancelled"}


class Attempt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    attempt_id: int = Field(gt=0)
    task_id: str
    repeat: int = Field(gt=0)
    status: Literal[
        "correct",
        "incorrect",
        "invalid_output",
        "timeout",
        "agent_error",
        "crash",
        "rate_limited",
        "runner_error",
        "grader_error",
        "cancelled",
    ]
    score: Literal[0, 1] | None
    duration_ms: float = Field(ge=0)
    elapsed_ms: float = Field(ge=0)
    concurrency: int = Field(gt=0)
    model: str | None = None
    cost: float | None = Field(default=None, ge=0)
    usage: dict[str, int] | None = None
    trace: str

    @property
    def trial(self):
        return (self.task_id, self.repeat)

    @model_validator(mode="after")
    def consistent(self):
        if self.score != score_for(self.status) or self.trace != _trace(self.attempt_id):
            raise ValueError("inconsistent attempt score or trace")
        return self


def score_for(status: str) -> int | None:
    return None if status in _PENDING else int(status == "correct")


def _trace(attempt_id: int) -> str:
    return f"traces/{attempt_id:08d}.json"


def _read_trace(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("attempt"), dict)
        or not isinstance(data.get("input"), dict)
        or not isinstance(data["input"].get("question"), str)
        or not {"output", "grade", "events", "reason", "stderr"} <= data.keys()
    ):
        raise ValueError(f"invalid trace: {path.name}")
    return data


def write_json(path: Path, data: dict):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _append(path: Path, row: Attempt):
    with path.open("ab") as log:
        log.write((row.model_dump_json() + "\n").encode())
        log.flush()
        os.fsync(log.fileno())


class History:
    """One append order, one accepted result per trial, all attempts retained."""

    def __init__(self, path: Path, manifest: Manifest):
        self.path = path
        self.manifest = manifest
        self.attempts: list[Attempt] = []
        self.accepted: dict[tuple[str, int], Attempt] = {}

    @classmethod
    def create(cls, path: Path, manifest: Manifest) -> "History":
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        (path / "traces").mkdir()
        (path / "trials.jsonl").touch()
        data = manifest.model_dump(mode="json")
        write_json(path / "manifest.json", {**data, "checksum": fingerprint(data)})
        return cls(path, manifest)

    @classmethod
    def read(cls, path: Path, *, repair: bool = False) -> "History":
        data = json.loads((path / "manifest.json").read_bytes())
        if not isinstance(data, dict) or data.pop("checksum", None) != fingerprint(data):
            raise ValueError("manifest checksum mismatch")
        history = cls(path, Manifest.model_validate(data))
        log = path / "trials.jsonl"
        refresh = False
        with log.open("rb+" if repair else "rb") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    if repair:
                        stream.truncate(stream.tell() - len(line))
                    break
                row = Attempt.model_validate_json(line)
                if row.status == "grader_error":
                    # A recovered trace is durable before its index is replaced.
                    stored = Attempt.model_validate(_read_trace(path / row.trace)["attempt"])
                    if stored != row:
                        if stored.status not in {
                            "correct",
                            "incorrect",
                        } or stored != row.model_copy(
                            update={"score": stored.score, "status": stored.status}
                        ):
                            raise ValueError("inconsistent recovered trace")
                        row = stored
                        refresh = True
                history._accept(row)

        # A crash between the atomic trace and the append must not repeat paid work.
        while (orphan := path / _trace(len(history.attempts) + 1)).exists():
            record = _read_trace(orphan)
            row = Attempt.model_validate(record["attempt"])
            history._accept(row)
            if repair:
                _append(log, row)
        if repair and refresh:
            history._refresh_index()
        return history

    def _refresh_index(self):
        with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as log:
            for row in self.attempts:
                log.write((row.model_dump_json() + "\n").encode())
            log.flush()
            os.fsync(log.fileno())
        os.replace(log.name, self.path / "trials.jsonl")

    def recover_grades(self, data: Benchmark):
        """Retry grading against intact answers without creating another paid attempt."""
        changed = False
        for i, row in enumerate(self.attempts):
            if row.status != "grader_error" or row.trial in self.accepted:
                continue
            trace = _read_trace(self.path / row.trace)
            if trace["attempt"] != row.model_dump() or not isinstance(trace["output"], str):
                raise ValueError("invalid saved answer for grading")
            if "[redacted]" in trace["output"]:
                raise ValueError("saved answer was redacted. Use rerun for this task")
            try:
                grade = self.manifest.benchmark.grader.grade(
                    trace["output"], data.tasks[row.task_id].answers
                )
            except (ValueError, ArithmeticError) as exc:
                raise ValueError("grading failed again. The saved answer was retained") from exc
            status = "correct" if grade["correct"] else "incorrect"
            fixed = row.model_copy(update={"status": status, "score": score_for(status)})
            trace.update(
                attempt=fixed.model_dump(),
                grade=redact(grade),
                correct=grade["correct"],
                original_grading_error=trace["reason"],
                reason=None,
            )
            write_json(self.path / row.trace, trace)
            self.attempts[i] = self.accepted[row.trial] = fixed
            changed = True
        if changed:
            self._refresh_index()

    def _accept(self, row: Attempt):
        if (
            row.attempt_id != len(self.attempts) + 1
            or row.trial in self.accepted
            or row.task_id not in self.manifest.task_hashes
            or row.repeat > self.manifest.repeats
        ):
            raise ValueError(f"invalid or duplicate trial record {row.attempt_id}")
        self.attempts.append(row)
        if row.score is not None:
            self.accepted[row.trial] = row

    def pending(self):
        for repeat in range(1, self.manifest.repeats + 1):
            for task_id in self.manifest.task_hashes:
                if (task_id, repeat) not in self.accepted:
                    yield task_id, repeat

    def record(self, trace: dict, *, status: str, **fields) -> Attempt:
        index = len(self.attempts) + 1
        row = Attempt(
            attempt_id=index, trace=_trace(index), status=status, score=score_for(status), **fields
        )
        self._accept(row)
        write_json(self.path / row.trace, {"attempt": row.model_dump(), **trace})
        _append(self.path / "trials.jsonl", row)
        return row

    def evidence(self, task_id: str | None = None):
        if task_id is not None and task_id not in self.manifest.task_hashes:
            raise ValueError(f"unknown task ID: {task_id}")
        for row in self.attempts:
            if task_id is not None and row.task_id != task_id:
                continue
            trace = _read_trace(self.path / row.trace)
            if trace.pop("attempt") != row.model_dump():
                raise ValueError(f"inconsistent trace for attempt {row.attempt_id}")
            yield {
                "schema_version": 1,
                "run_id": self.manifest.run_id,
                "parent_run_id": self.manifest.parent_run_id,
                "agent": self.manifest.agent.name,
                "agent_hash": self.manifest.agent_hash,
                "benchmark": self.manifest.benchmark.name,
                "task_hash": self.manifest.task_hashes[row.task_id],
                "grader": self.manifest.benchmark.grader.model_dump(),
                **row.model_dump(),
                **trace,
            }


@contextmanager
def writer(path: Path):
    with (path / "manifest.json").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("run already has an active writer") from None
        yield History.read(path, repair=True)
