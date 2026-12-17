# Evaluate a workflow produced by DMRL

The [adapter](adapter.py) expects a DMRL environment that provides `dmrl.aflow.load_workflow` and a configured `executor`. It reads a question, loads one **trusted, already selected** math workflow, awaits it and emits the answer and available usage. A fresh workflow instance avoids adding the same cumulative cost twice.

The evaluator itself has no DMRL dependency. The optional example uses DMRL's executor for the single-call baseline as well. Both paths can use a paid provider. Stick to the [offline tutorial](../../README.md) until you intend to make model calls.

## Configure the two runs

In the project root, replace the example round directory with your own. Use absolute paths because the agent runs in a temporary working directory. Change the model label to match your executor.

```bash
dmrl="$(cd ../dmrl && pwd)"
round="$dmrl/runs/YOUR_EXPERIMENT/c/gsm8k/round_2"
export NEMO_OO_PROJECT_DIR="$dmrl/.nooa"
export LITELLM_LOCAL_MODEL_COST_MAP=True
```

Create two local manifests. The shell expands the paths when writing them. Keep keys out of both files. The selected graph file is part of the run fingerprint. For Python workflows, provide the round directory and declare the revision explicitly.

```bash
cat > selected.local.yaml <<EOF
name: selected-workflow
protocol: stdio-jsonl-v1
model: executor
command: ["$dmrl/.venv/bin/python", "examples/dmrl/adapter.py", "$round/graph.json"]
EOF

cat > baseline.local.yaml <<EOF
name: single-call
protocol: stdio-jsonl-v1
model: executor
command: ["$dmrl/.venv/bin/python", "examples/dmrl/adapter.py", "--baseline"]
EOF

uv run agent-regression check selected.local.yaml
uv run agent-regression check baseline.local.yaml
uv run agent-regression prepare gsm8k/aflow-test --source "$dmrl/data/aflow/gsm8k_test.jsonl"
```

## Start small

The next commands run actual agents. Begin with one question and one process. Verify model identity, responses, cost and latency before increasing the sample or parallelism.

```bash
uv run agent-regression run baseline.local.yaml --benchmark gsm8k/aflow-test --sample 1 --timeout 120 --out runs/baseline-one
uv run agent-regression run selected.local.yaml --benchmark gsm8k/aflow-test --sample 1 --timeout 120 --out runs/selected-one
uv run agent-regression compare runs/baseline-one runs/selected-one
```

For a larger comparison, use new output directories and the same `--sample 100 --jobs 4` on both sides. Omitting `--sample` selects all 1,055 questions. Pass a local dataset path to `--benchmark` for a second experiment. This example passes only the question to DMRL. Extend the adapter to read files if a workflow uses them.

The adapter translates exceptions with HTTP status 429 on the exception or its response to the [explicit throttle message](../README.md). Handle provider-specific exceptions in the adapter if they expose throttling in another way. An unhandled exception exits the adapter and scores zero. One workflow may issue several model calls in parallel even at `--jobs 1`.
