"""Local evaluation scheduling. Only the coordinator writes history."""

import random
import tempfile
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path
from threading import Event
from time import monotonic

from .agent import Agent, Exchange, Final, exchange, redact
from .benchmarks import Benchmark, Dataset, load_benchmark
from .history import History, Manifest, writer

VERSION = version("agent-regression")


def _resolve(manifest: Manifest) -> Benchmark:
    agent = Agent.load(manifest.agent_path)
    if agent != manifest.agent or agent.fingerprint() != manifest.agent_hash:
        raise ValueError("agent has changed since this run. Start a new run")
    if manifest.evaluator_version != VERSION:
        raise ValueError("evaluator version has changed. Start a new run")
    data = load_benchmark(manifest.benchmark)
    identity = data.identity()
    if (not manifest.parent_run_id and identity.keys() != manifest.task_hashes.keys()) or any(
        identity.get(key) != value for key, value in manifest.task_hashes.items()
    ):
        raise ValueError("benchmark inputs, references or attachments have changed")
    return data


def run(agent_path: Path, spec: Dataset, out: Path, cancel: Event, **settings) -> History:
    agent = Agent.load(agent_path)
    data = load_benchmark(spec)
    manifest = Manifest(
        agent_path=agent_path.absolute(),
        agent=agent,
        agent_hash=agent.fingerprint(),
        evaluator_version=VERSION,
        benchmark=spec,
        source_hash=data.source_hash,
        task_hashes=data.identity(),
        file_hashes=data.file_hashes,
        selection_sha256=data.selection_hash(),
        **settings,
    )
    History.create(out, manifest)
    with writer(out) as history:
        return _schedule(history, data, cancel)


def resume(path: Path, cancel: Event) -> History:
    with writer(path) as history:
        if len(history.accepted) == history.manifest.planned:
            return history
        data = _resolve(history.manifest)
        history.recover_grades(data)
        return _schedule(history, data, cancel)


def rerun(path: Path, task_id: str, out: Path, cancel: Event) -> History:
    parent = History.read(path).manifest
    if task_id not in parent.task_hashes:
        raise ValueError(f"unknown task ID: {task_id}")
    data = _resolve(parent)
    data.tasks = {task_id: data.tasks[task_id]}
    manifest = Manifest(
        **parent.model_dump(
            exclude={"run_id", "parent_run_id", "task_hashes", "selection_sha256", "file_hashes"}
        ),
        parent_run_id=parent.run_id,
        task_hashes=data.identity(),
        file_hashes={f: data.file_hashes[f] for f in data.tasks[task_id].files},
        selection_sha256=data.selection_hash(),
    )
    History.create(out, manifest)
    with writer(out) as history:
        return _schedule(history, data, cancel)


def _execute(config: Manifest, data: Benchmark, trial, cancel: Event) -> dict:
    task_id, repeat = trial
    task = data.tasks[task_id]
    request = {
        "type": "start",
        "id": task.id,
        "question": task.question,
        "files": task.files,
        "seed": config.seed + repeat - 1,
        "limits": {"timeout_seconds": config.timeout},
    }
    started = monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="agent-regression-") as temp:
            data.stage(task, Path(temp))
            result = exchange(config.agent, request, Path(temp), config.timeout, cancel)
    except (OSError, ValueError) as exc:
        result = Exchange("runner_error", reason=str(exc))
    elapsed = (monotonic() - started) * 1000
    terminal = result.terminal
    grade = None
    if result.status == "completed" and isinstance(terminal, Final):
        try:
            grade = config.benchmark.grader.grade(terminal.output, task.answers)
            result.status = "correct" if grade["correct"] else "incorrect"
        except (ArithmeticError, ValueError) as exc:
            result.status, result.reason = "grader_error", str(exc)

    return {
        "task_id": task_id,
        "repeat": repeat,
        "status": result.status,
        "duration_ms": round(elapsed, 3),
        "model": redact(terminal.model) if terminal else None,
        "cost": terminal.cost if terminal else None,
        "usage": terminal.usage if terminal else None,
        "trace": redact(
            {
                "input": request,
                "events": result.events or None,
                "terminal": terminal.model_dump(exclude_none=True) if terminal else None,
                "output": terminal.output if isinstance(terminal, Final) else None,
                "stderr": result.stderr or None,
                "reason": result.reason,
                "grade": grade,
                "correct": grade["correct"] if grade else None,
            }
        ),
    }


def _schedule(history: History, data: Benchmark, cancel: Event) -> History:
    config = history.manifest
    queue = deque(history.pending())
    active = {}
    retries = Counter()
    cap = config.jobs
    start = monotonic()
    previous = history.attempts[-1].elapsed_ms if history.attempts else 0
    paused_until = start
    with ThreadPoolExecutor(max_workers=cap) as pool:
        try:
            while active or (queue and not cancel.is_set()):
                if monotonic() >= paused_until and not cancel.is_set():
                    while queue and len(active) < cap:
                        trial = queue.popleft()
                        active[pool.submit(_execute, config, data, trial, cancel)] = trial
                if not active:
                    cancel.wait(min(0.1, max(0, paused_until - monotonic())))
                    continue
                finished, _ = wait(active, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in finished:
                    concurrency = len(active)
                    trial = active.pop(future)
                    result = future.result()
                    row = history.record(
                        **result,
                        concurrency=concurrency,
                        elapsed_ms=round(previous + (monotonic() - start) * 1000, 3),
                    )
                    if row.status == "rate_limited":
                        cap = max(1, cap // 2)
                        hint = result["trace"]["terminal"].get("retry_after", 0)
                        delay = min(30.0, 0.5 * 2 ** min(retries[trial], 6))
                        paused_until = max(
                            paused_until, monotonic() + max(hint, random.uniform(delay / 2, delay))
                        )
                        if retries[trial] < config.retries:
                            retries[trial] += 1
                            queue.append(trial)
        except BaseException:
            cancel.set()
            raise
    return history
