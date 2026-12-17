# Agent Regression

Compare two local agents on the same questions. See which tasks improved or regressed, inspect tool events, and measure latency, usage and cost. A small adapter can connect an agent written in any language through JSON Lines.

**v0.1 runs on your computer.** There is no hosted account, upload or background worker. The examples run offline after installation. An agent can contact its own model provider. Only run trusted programs.

## First comparison

Use Linux, macOS or WSL, Python 3.11+ and [uv](https://docs.astral.sh/uv/). The checkout pins Python 3.12. Run these commands from the project root.

```bash
uv sync --locked
uv run agent-regression check examples/base/agent.yaml
uv run agent-regression run examples/base/agent.yaml --benchmark demo --jobs 4 --out runs/base
uv run agent-regression run examples/new/agent.yaml --benchmark demo --jobs 4 --out runs/new
uv run agent-regression compare runs/base runs/new
```

The two offline examples make deliberate mistakes. The candidate answers one more question correctly, but it also introduces a regression.

```text
Metric                      Base            New          Change
Accuracy                   70.0%          80.0%        +10.0 pp
Correct                     7/10           8/10

Fixed            02, 07
Regressed        04
Both missed      09
```

Inspect question 04. The addition tool returned 9 and the candidate answered 10. A single-task rerun creates a new, linked run. Choose a new output directory each time.

```bash
uv run agent-regression show runs/new --task 04
uv run agent-regression rerun runs/new --task 04 --out runs/investigate-04
uv run agent-regression report runs/new --format json
uv run agent-regression export runs/new --format jsonl > evidence.jsonl
```

Use `uv run --offline agent-regression --help` after setup. To put the command on your PATH without the development tools, run `uv tool install .`. The examples live in this checkout.

## Bring an agent and a benchmark

- [Connect an agent](examples/README.md). A YAML manifest names a command. A fresh process reads one question from stdin, writes one final answer to stdout and exits. Tool events are optional. No agent SDK is required.
- [Evaluate a selected DMRL workflow](examples/dmrl/README.md). Use its own interpreter, dependencies and provider settings. The evaluator never runs workflow search.
- [Prepare GSM8K or import a custom dataset](BENCHMARKS.md). Use a pinned download, an existing local file or a JSONL/CSV dataset with private attachments and multiple accepted answers.

```bash
uv run agent-regression run examples/base/agent.yaml --benchmark examples/custom/tasks.jsonl --grader text --out runs/custom
```

## Running and recovering an experiment

| Option | Behavior |
| --- | --- |
| `--jobs N` | Keep up to N agents in flight. Default 1. Start the next question as soon as a slot opens. |
| `--sample N` | Select a deterministic subset by hashed question text. Omit to run all tasks. |
| `--repeats N` | Run each task N times. Default 1. `--seed` starts at 0 and advances by repeat. The adapter decides how to use it. |
| `--timeout S` | Kill the process group after S seconds. Default 60 per attempt. |
| `--retries N` | Allow N extra attempts after an explicit rate limit. Default 2. Reduce parallelism and back off before retrying. |
| `--format json` | Render machine-readable results. Use `--format jsonl` for export. |

Ctrl+C stops dispatch, terminates active processes and preserves completed work. Continue a partial run with `uv run agent-regression resume runs/new`. Resume uses the original paths, settings, executable and input hashes. Keep those files available. A new evaluation can incur provider charges.

Each run stores `manifest.json`, `trials.jsonl`, individual `traces/` and a derived `summary.json`. Copy the directory to inspect or compare it offline. `report` regenerates the summary. `export` writes one record per attempt with IDs, inputs, events, answer, nullable correctness, status, score and grading evidence. Attachments are referenced by path. Keep the original files separately.

## Read the scores

Each trial has one accepted score. A correct answer scores 1. Wrong answers, crashes, malformed output and agent timeouts score 0. A missing answer has unknown correctness even when its score is 0. A platform failure or unresolved throttle leaves the trial pending. Pending runs have no final accuracy.

Average the repeats within each task, then average the task means. Compare two completed runs only when IDs, questions, references, attachments, graders and repeat counts match. An improvement or regression is a change in the task mean. Other pairs get separate summaries. Differences in model, tools, budget, seeds or parallelism appear as warnings.

The runner measures elapsed time and accepted trial latency. Attempt totals include retries. Model identity, token counts and USD costs are agent-reported. Missing cost stays unknown. Four concurrent questions can trigger many more than four simultaneous model calls.

Exit codes are `0` for a completed command, `1` for an evaluation with pending trials, `2` for invalid input or file errors and `130` for interruption. Wrong answers alone do not cause a nonzero exit.

## Development

See [contribution instructions](CONTRIBUTING.md), the [glossary](GLOSSARY.md) and [security notes](SECURITY.md). Original code is distributed under [Apache-2.0](LICENSE). Benchmark data and third-party agents are distributed separately.
