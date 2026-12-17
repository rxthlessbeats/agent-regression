"""English terminal output and argument parsing for the local evaluator."""

import argparse
import csv
import json
import signal
import sys
from pathlib import Path
from threading import Event

from pydantic import ValidationError

from .agent import Agent, redact
from .benchmarks import GSM8K, Dataset, prepare
from .evaluation import VERSION, rerun, resume, run
from .grading import Grader
from .history import History, write_json
from .reports import compare, summarize


def _parser():
    parser = argparse.ArgumentParser(
        prog="agent-regression", description="Evaluate trusted local agents."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    commands = parser.add_subparsers(dest="action", required=True)

    def command(name, help_text, formats=("text", "json")):
        p = commands.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--format", choices=formats, default=formats[0])
        return p

    command("check", "Validate an agent manifest without launching it.").add_argument(
        "agent", type=Path
    )
    cache = command("prepare", "Cache pinned GSM8K data from a local file or explicit download.")
    cache.add_argument("benchmark", choices=GSM8K)
    cache.add_argument("--source", type=Path, help="Local pinned JSONL file. No network access.")
    start = command("run", "Start a new run in a new directory.")
    start.add_argument("agent", type=Path)
    start.add_argument(
        "--benchmark", required=True, help="demo, gsm8k/test, gsm8k/aflow-test or .jsonl/.csv"
    )
    start.add_argument("--out", required=True, type=Path)
    start.add_argument("--grader", choices=["text", "numeric", "gsm8k-original"])
    start.add_argument("--tolerance", type=float, help="Absolute numeric tolerance (default 1e-6).")
    start.add_argument("--jobs", type=int, default=1, help="Maximum concurrent agent processes.")
    start.add_argument("--timeout", type=float, default=60, help="Seconds per attempt.")
    start.add_argument("--repeats", type=int, default=1)
    start.add_argument("--seed", type=int, default=0, help="Seed sent to the agent on repeat one.")
    start.add_argument(
        "--retries", type=int, default=2, help="Additional attempts on explicit throttling."
    )
    start.add_argument("--sample", type=int, help="First N questions by SHA-256 of question text.")
    start.add_argument("--id-column", default="id")
    start.add_argument("--question-column", default="question")
    start.add_argument("--answer-column", action="append", help="Repeat for alternate answers.")
    start.add_argument("--files-column", default="files")
    for name, desc in (
        ("resume", "Fill unresolved trials after checking the original inputs."),
        ("rerun", "Start a new linked run for one question."),
        ("report", "Rebuild a report from the saved history offline."),
        ("show", "Inspect a task and its observed events offline."),
        ("export", "Write one JSONL record per attempt to standard output."),
    ):
        cmd = command(name, desc, ("jsonl",) if name == "export" else ("text", "json"))
        cmd.add_argument("path", type=Path, metavar="RUN")
        if name in ("rerun", "show"):
            cmd.add_argument("--task", required=True)
        if name == "rerun":
            cmd.add_argument("--out", required=True, type=Path)
    paired = command(
        "compare", "Compare saved runs offline, pairing only matching tasks and graders."
    )
    paired.add_argument("base", type=Path)
    paired.add_argument("new", type=Path)
    return parser


def _dataset(args):
    built_in = args.benchmark in (*GSM8K, "demo")
    name = args.grader or ("numeric" if built_in else "text")
    if args.tolerance is not None and name != "numeric":
        raise ValueError("--tolerance needs --grader numeric")
    return Dataset(
        name=args.benchmark if built_in else str(Path(args.benchmark).absolute()),
        grader=Grader(name=name, tolerance=1e-6 if args.tolerance is None else args.tolerance),
        sample=args.sample,
        id_column=args.id_column,
        question_column=args.question_column,
        answer_columns=args.answer_column or ["answers"],
        files_column=args.files_column,
    )


def _number(value, suffix=""):
    return "unknown" if value is None else f"{value:,.2f}{suffix}"


def _summary(report: dict) -> str:
    counts = report["attempt_statuses"]
    reported, measured = report["reported"], report["measured"]
    accuracy = "pending" if report["accuracy"] is None else f"{report['accuracy']:.1%}"
    rate = report["all_repeats_passed"]
    timeouts = report["timeout_rate"]
    cost = reported["total_cost_usd"]
    total = "unknown" if cost is None else f"${cost:.6f}"
    usage = reported["usage"] if reported["usage"] is not None else "unknown"
    return "\n".join(
        [
            f"{report['agent']}  |  {report['benchmark']}  |  {report['grader']['name']}  |  {report['status']}",
            f"Accuracy       {accuracy}   ({report['correct']} correct, {report['accepted']}/{report['planned']} accepted)",
            f"All repeats    {rate:.1%}" if rate is not None else "All repeats    pending",
            f"Timeout rate   {timeouts:.1%}" if timeouts is not None else "Timeout rate   pending",
            f"Attempts       {report['attempts']}  "
            + "  ".join(f"{k}={v}" for k, v in counts.items()),
            f"Latency        p50 {_number(measured['latency_p50_ms'], ' ms')}  p95 {_number(measured['latency_p95_ms'], ' ms')}",
            f"Throughput     {_number(measured['trials_per_minute'])} trials/min  peak jobs {measured['peak_jobs']}",
            f"Reported cost  {total}   ({reported['cost_attempts']}/{report['attempts']} attempts)",
            f"Reported usage {usage}   ({reported['usage_attempts']}/{report['attempts']} attempts)",
        ]
    )


def _comparison(result):
    a, b = result["base"], result["new"]
    delta = result["delta"]
    if delta is None:
        sections = [_summary(a), _summary(b)]
        sections.append("No paired changes. " + ", ".join(result["incompatible"]))
    else:

        def row(label, left, right, change=""):
            return f"{label:<17}{left:>15}{right:>15}{change:>16}".rstrip()

        lines = [
            f"{a['benchmark']} · {a['grader']['name']} · {a['repeats']} repeat{'s' if a['repeats'] != 1 else ''}",
            row("Metric", "Base", "New", "Change"),
            row("Agent", a["agent"], b["agent"]),
            row(
                "Accuracy",
                f"{a['accuracy']:.1%}",
                f"{b['accuracy']:.1%}",
                f"{delta['accuracy_pp']:+.1f} pp",
            ),
            row("Correct", f"{a['correct']}/{a['planned']}", f"{b['correct']}/{b['planned']}"),
            row("All repeats", f"{a['all_repeats_passed']:.1%}", f"{b['all_repeats_passed']:.1%}"),
        ]
        for percentile in ("p50", "p95"):
            key = f"latency_{percentile}_ms"
            lines.append(
                row(
                    f"Latency {percentile}",
                    _number(a["measured"][key], " ms"),
                    _number(b["measured"][key], " ms"),
                    f"{delta[key]:+.2f} ms",
                )
            )
        costs = [r["reported"]["total_cost_usd"] for r in (a, b)]
        lines.append(
            row(
                "Cost (USD)",
                *("unknown" if c is None else f"{c:.6f}" for c in costs),
                "unavailable" if delta["cost_usd"] is None else f"{delta['cost_usd']:+.6f}",
            )
        )
        lines.append(row("Peak jobs", a["measured"]["peak_jobs"], b["measured"]["peak_jobs"]))
        lines.append("")
        for label, name in (
            ("Fixed", "fixed"),
            ("Regressed", "regressed"),
            ("Both missed", "both_missed"),
        ):
            lines.append(f"{label:<17}" + (", ".join(delta[name]) or "none"))
        sections = ["\n".join(lines)]
    sections.append(
        "Model and usage are self-reported."
        + "".join(f"\n  - {note}" for note in result["resource_notes"])
    )
    return "\n\n".join(sections)


def _dispatch(args, cancel: Event) -> int:
    action = args.action
    if action == "check":
        agent = Agent.load(args.agent)
        data = {"name": agent.name, "protocol": agent.protocol, "fingerprint": agent.fingerprint()}
        text = f"Valid manifest for {agent.name} ({agent.protocol})"
    elif action == "prepare":
        target = prepare(args.benchmark, args.source)
        data = {"benchmark": args.benchmark, "cache": str(target)}
        text = f"Prepared {args.benchmark} in {target}"
    elif action == "compare":
        data = compare(History.read(args.base), History.read(args.new))
        text = _comparison(data)
    elif action in {"show", "export"}:
        history = History.read(args.path)
        if action == "export":
            for row in history.evidence():
                print(json.dumps(row, ensure_ascii=False, allow_nan=False))
            return 0
        data = list(history.evidence(args.task))
        if not data:
            raise ValueError(f"no attempts yet for task {args.task}")
        text = "\n\n".join(
            f"Task {r['task_id']} · repeat {r['repeat']} · {r['status']}\n"
            f"{r['input']['question']}\n"
            f"Events   {json.dumps(r['events'], ensure_ascii=False) if r['events'] else 'unavailable'}\n"
            f"Output   {r['output']}\n"
            f"Grade    {r['grade'] or r['reason']}\n"
            f"Stderr   {r['stderr'] or 'none'}"
            for r in data
        )
    else:
        if action == "run":
            history = run(
                args.agent,
                _dataset(args),
                args.out,
                cancel,
                seed=args.seed,
                repeats=args.repeats,
                jobs=args.jobs,
                timeout=args.timeout,
                retries=args.retries,
            )
        elif action == "resume":
            history = resume(args.path, cancel)
        elif action == "rerun":
            history = rerun(args.path, args.task, args.out, cancel)
        else:
            history = History.read(args.path)
        data = summarize(history)
        write_json(history.path / "summary.json", data)
        text = _summary(data)
        print(json.dumps(data, ensure_ascii=False) if args.format == "json" else text)
        if cancel.is_set():
            return 130
        return int(action != "report" and bool(data["pending"]))
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.format == "json" else text)
    return 0


def main(argv=None):
    args = _parser().parse_args(argv)
    cancel = Event()
    previous = {}
    if args.action in {"run", "resume", "rerun"}:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: cancel.set())
    try:
        return _dispatch(args, cancel)
    except ValidationError as exc:
        err = exc.errors(include_input=False)[0]
        field = ".".join(map(str, err["loc"])) or "record"
        print(f"agent-regression: {field}: {err['msg']}", file=sys.stderr)
    except FileExistsError as exc:
        print(
            f"agent-regression: {exc.filename} already exists. Use resume or a new --out.",
            file=sys.stderr,
        )
    except (OSError, ValueError, csv.Error) as exc:
        print(f"agent-regression: {redact(str(exc))}", file=sys.stderr)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 2
