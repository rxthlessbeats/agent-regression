# Agent Regression glossary

- **Agent** — A versioned program evaluated on questions. An **adapter** speaks the standard I/O protocol on its behalf.
- **Benchmark** — A set of identified questions, accepted answers, optional files and a grading rule. A **selection** freezes the tasks used in one experiment.
- **Task** — One question identified by a stable string ID. Matching text, references and file contents matter as well as the ID.
- **Run** — One agent version evaluated on a fixed selection under recorded settings.
- **Trial** — A task at one repeat index in a run. It has at most one accepted score.
- **Attempt** — One execution for a trial. A retry creates another attempt. Every attempt contributes its known cost.
- **Trace** — The input, observable events, terminal message, diagnostics and grading evidence for an attempt.
- **Resume** — Continue unresolved trials in the original run. A **rerun** creates a linked run for one task and preserves the original history.
