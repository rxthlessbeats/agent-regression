"""Compute comparable results from the accepted trials and the full attempt history."""

from collections import Counter, defaultdict
from math import ceil, fsum
from statistics import median

from .history import History


def summarize(history: History) -> dict:
    manifest = history.manifest
    attempts = history.attempts
    accepted = history.accepted
    complete = len(accepted) == manifest.planned
    per_task = defaultdict(list)
    for row in accepted.values():
        per_task[row.task_id].append(row.score)
    means = {
        key: sum(per_task[key]) / manifest.repeats
        if len(per_task[key]) == manifest.repeats
        else None
        for key in manifest.task_hashes
    }
    elapsed = attempts[-1].elapsed_ms if attempts else 0
    durations = sorted(row.duration_ms for row in accepted.values())
    costs = [r.cost for r in attempts if r.cost is not None]
    usage = [r.usage for r in attempts if r.usage is not None]
    tokens = Counter()
    for counts in usage:
        tokens.update(counts)
    return {
        "run_id": manifest.run_id,
        "parent_run_id": manifest.parent_run_id,
        "agent": manifest.agent.name,
        "benchmark": manifest.benchmark.name,
        "grader": manifest.benchmark.grader.model_dump(),
        "status": "complete" if complete else "incomplete",
        "repeats": manifest.repeats,
        "planned": manifest.planned,
        "accepted": len(accepted),
        "attempts": len(attempts),
        "pending": manifest.planned - len(accepted),
        "attempt_statuses": dict(sorted(Counter(r.status for r in attempts).items())),
        "correct": sum(r.score for r in accepted.values()),
        "accuracy": fsum(means.values()) / len(means) if complete else None,
        "all_repeats_passed": sum(v == 1 for v in means.values()) / len(means)
        if complete
        else None,
        "timeout_rate": sum(r.status == "timeout" for r in accepted.values()) / len(accepted)
        if accepted
        else None,
        "tasks": means,
        "measured": {
            "elapsed_ms": elapsed,
            "attempt_ms": round(fsum(r.duration_ms for r in attempts), 3),
            "latency_p50_ms": median(durations) if durations else None,
            "latency_p95_ms": durations[ceil(len(durations) * 0.95) - 1] if durations else None,
            "trials_per_minute": 60_000 * len(accepted) / elapsed if elapsed else None,
            "peak_jobs": max((a.concurrency for a in attempts), default=0),
        },
        "declared": {
            **manifest.agent.model_dump(include={"model", "tools", "budget"}),
            "jobs": manifest.jobs,
            "timeout": manifest.timeout,
            "seed": manifest.seed,
        },
        "reported": {
            "models": sorted({r.model for r in attempts if r.model is not None}),
            "usage": dict(tokens) if usage else None,
            "usage_attempts": len(usage),
            "known_cost_usd": fsum(costs) if costs else None,
            "cost_attempts": len(costs),
            "total_cost_usd": fsum(costs) if costs and len(costs) == len(attempts) else None,
        },
    }


def compare(base: History, new: History) -> dict:
    left, right = base.manifest, new.manifest
    a, b = summarize(base), summarize(new)
    blockers = []
    if a["pending"] or b["pending"]:
        blockers.append("incomplete run")
    if left.task_hashes.keys() != right.task_hashes.keys():
        blockers.append("different task IDs")
    elif left.task_hashes != right.task_hashes:
        blockers.append("changed questions, references or attachments")
    if left.benchmark.grader != right.benchmark.grader:
        blockers.append("different grader or settings")
    if left.repeats != right.repeats:
        blockers.append("different repeat counts")

    notes = []
    for field, value in a["declared"].items():
        other = b["declared"][field]
        if value is None or other is None:
            notes.append(f"{field} not declared for both agents")
        elif value != other:
            notes.append(f"different declared {field}")
    if a["measured"]["peak_jobs"] != b["measured"]["peak_jobs"]:
        notes.append("different observed concurrency")
    if a["reported"]["models"] != b["reported"]["models"]:
        notes.append("different reported models")
    for name, report in (("base", a), ("new", b)):
        for key in ("usage", "cost"):
            if report["reported"][key + "_attempts"] != report["attempts"]:
                notes.append(f"{name} {key} missing for some or all attempts")
    delta = None
    if not blockers:
        changes = {key: b["tasks"][key] - a["tasks"][key] for key in sorted(a["tasks"])}
        ca, cb = a["reported"]["total_cost_usd"], b["reported"]["total_cost_usd"]
        delta = {
            "accuracy_pp": round(100 * (b["accuracy"] - a["accuracy"]), 9),
            "fixed": [k for k, d in changes.items() if d > 0],
            "regressed": [k for k, d in changes.items() if d < 0],
            "both_missed": [k for k, d in changes.items() if d == 0 and a["tasks"][k] == 0],
            "task_deltas": changes,
            "cost_usd": cb - ca if ca is not None and cb is not None else None,
            **{
                k: b["measured"][k] - a["measured"][k] for k in ("latency_p50_ms", "latency_p95_ms")
            },
        }
    return {"base": a, "new": b, "incompatible": blockers, "resource_notes": notes, "delta": delta}
