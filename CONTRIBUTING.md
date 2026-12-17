# Contributing

Work from a local checkout on Linux, macOS or WSL. [uv](https://docs.astral.sh/uv/) manages Python, the environment and `uv.lock`. The default development interpreter is Python 3.12.

```bash
uv sync --locked
uv run pre-commit install
uv run pre-commit run --all-files
uv run pytest -q
uv build
```

The local hooks check the lock, run Ruff lint and formatting, then run offline tests. `--all-files` looks at tracked files. To check a new file before staging, run `uv run ruff check .` and `uv run ruff format --check .`. Keep `uv.lock` with dependency changes. CI uses synthetic inputs and no model keys.

## Where to change behavior

| Module | Responsibility |
| --- | --- |
| `agent.py` | Validate the manifest, isolate the working directory from launch paths, bound process I/O and interpret the terminal outcome. |
| `benchmarks.py` and `grading.py` | Validate datasets, stage verified files, define task identity, extract and grade answers. |
| `evaluation.py` | Schedule independent attempts, cancel active work and back off after explicit throttling. |
| `history.py` and `reports.py` | Retain attempts, recover interrupted writes, account for costs and calculate comparable results. |
| `cli.py` | Parse options and render the results. |

Read the [glossary](GLOSSARY.md) before changing trial accounting. Test through an interface used by callers. A failure involving stdout and process exit needs an executable fixture. A recovery failure needs a real temporary directory. Test a grader directly when extraction alone is at issue.

For a pull request, explain the behavior change, show a minimal example, and include a regression test. Keep third-party data, proprietary agents, keys, run directories and raw traces out of Git. For a security concern, follow [SECURITY.md](SECURITY.md).
