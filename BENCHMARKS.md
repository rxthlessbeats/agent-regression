# Benchmarks and grading

## Built-in datasets

`demo` contains ten synthetic arithmetic questions and needs no data preparation. The two GSM8K selections share the [pinned OpenAI test data](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl).

| Benchmark | Questions | Use |
| --- | ---: | --- |
| `gsm8k/aflow-test` | 1,055 | Compare agents after selection on the 264 AFlow validation questions. |
| `gsm8k/test` | 1,319 | Evaluate on the entire original test split, including those 264 questions. |

Prepare each desired selection explicitly. Only `prepare` can download data. The evaluator verifies a pinned SHA-256 before caching the file under `$XDG_CACHE_HOME/agent-regression` or `~/.cache/agent-regression`. Subsequent runs verify the cache offline.

```bash
uv run agent-regression prepare gsm8k/aflow-test
uv run agent-regression prepare gsm8k/test
```

To prepare offline, supply an exact local copy. The AFlow selection accepts either the original OpenAI test file or the AFlow test file used by DMRL.

```bash
uv run agent-regression prepare gsm8k/aflow-test --source ../dmrl/data/aflow/gsm8k_test.jsonl
```

The packaged [selection index](src/agent_regression/aflow-selection.txt) lists the 264 zero-based rows to omit from the OpenAI test file. The partition was checked against [AFlow](https://github.com/FoundationAgents/AFlow#datasets) by matching question text and numeric answers. The evaluator uses the original `gsm8k-test-N` identifiers. The held-out split cannot guarantee that an agent has never seen a question.

| Input file | SHA-256 |
| --- | --- |
| OpenAI `test.jsonl` | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| AFlow `gsm8k_test.jsonl` | `2b8372f7b81d842fea01efb66193152b42506e2b23c890c3d90d2aef228dd788` |

For a quick trial, use the same `--sample 100` on both runs. Selection sorts the SHA-256 digests of the original UTF-8 question strings, breaking ties by task ID. AFlow's first 100 produce selection hash `fc5c29d12971c557579b52aa6901a03cae9eaf0fe911a0764d97b861fd286ba4`. The evaluator hashes the ordered hex strings with one LF after each. The comparison also checks references and files.

## Custom JSONL

Use one object per line and UTF-8. The default fields are `id`, `question`, `answers` and optional `files`. A single answer may be a string or number. Use strings when the exact spelling matters. Every reference must be nonempty.

```jsonl
{"id":"d1","question":"Top city?","answers":["NYC","New York"],"files":["rank.csv"]}
{"id":"d2","question":"12 + 7?","answers":["19","nineteen"]}
```

## Custom CSV

Use a header row. Map custom field names for either input format. Repeat `--answer-column` for alternatives. An attachment field can hold a path or a JSON array of paths.

```bash
uv run agent-regression run examples/base/agent.yaml \
  --benchmark examples/custom/tasks.csv --grader text \
  --id-column key --question-column prompt \
  --answer-column primary --answer-column alternative \
  --files-column attachment --out runs/custom-csv
uv run agent-regression compare runs/custom runs/custom-csv
```

The [JSONL](examples/custom/tasks.jsonl) and [CSV](examples/custom/tasks.csv) examples describe the same tasks and can be compared after the quickstart. The evaluator validates the whole dataset, including rows outside the requested sample, before launching agents.

Attachment paths are relative to the dataset directory. Use regular files up to 32 MiB each, at most 32 files per question. Absolute paths, traversal, symlinks and links to the dataset itself are rejected. Each trial receives read-only copies of its own files in the fresh working directory. The adapter handles PDFs, images and other formats. This convenience does not sandbox local code.

## Graders

| `--grader` | Matching rule |
| --- | --- |
| `numeric` | Default for built-ins. Compare the last signed number, including scientific notation such as `1e-5`, after removing thousands separators. Use `--tolerance` for absolute error, inclusive, default `0.000001`. No extracted number scores 0. |
| `text` | Default for imported datasets. Strip surrounding whitespace and compare case-sensitive strings. |
| `gsm8k-original` | Match the [original evaluator](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py#L22-L39). Compare the first number following `#### ` as text after removing commas. |

Any matching reference earns one point. For a gold answer of `#### 4`, a bare `4.0` passes numeric grading. Original-format grading requires `#### 4` and rejects `#### 4.0`. Always use a grader suited to all rows in the file. A custom benchmark supplies data only.
