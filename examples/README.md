# Writing an agent adapter

An adapter is an executable that consumes one UTF-8 JSON line and exits. Use any language. The [demo adapter](arithmetic.py) intentionally makes a few mistakes for comparison tests.

## A minimal Python example

Save this as `agent.py` next to `agent.yaml`. It can solve the addition questions in `demo`.

```python
import json

task = json.loads(input())
numbers = task["question"].rstrip("?").split(" + ")
print(json.dumps({"type": "final", "output": str(sum(map(int, numbers)))}))
```

```yaml
name: addition
protocol: stdio-jsonl-v1
command: ["python", "agent.py"]
revision: "1"
model: offline
tools: []
budget: {model_calls: 0}
```

Only `name`, `protocol` and `command` are required. Pydantic validates the manifest. The command is a nonempty list of arguments. The runner searches PATH for a bare executable and resolves existing relative file and directory arguments against the manifest directory. Use explicit paths to scripts. There is no shell variable expansion. A fresh process runs in a fresh working directory for each attempt.

```bash
uv run agent-regression check agent.yaml
uv run agent-regression run agent.yaml --benchmark demo --out runs/add
```

`check` validates the launch configuration without executing the command. `run` records a fingerprint of the resolved manifest, executable and directly named files. Include a `revision` for transitive imports, directory contents or model settings that the file hashes cannot capture. Never put credentials in command arguments.

## JSON Lines v1

The runner sends a `start` message and closes stdin. The agent receives only the question, task ID, relative attachment names, seed and limits. Scores and reference answers stay with the evaluator.

```jsonl
{"type":"start","id":"04","question":"4 + 5?","files":[],"seed":0,"limits":{"timeout_seconds":60.0}}
```

The shortest valid response is one terminal line.

```jsonl
{"type":"final","output":"9"}
```

An adapter can also report observable steps and measured usage. Emit one object per line. Use a distinct `call_id` for each tool call and match it with a result before the final answer. An event needs a `kind`. Other fields describe the observation. Report cost in USD for this attempt only.

```jsonl
{"type":"event","kind":"tool_call","call_id":"c1","name":"add","args":[4,5]}
{"type":"event","kind":"tool_result","call_id":"c1","result":9}
{"type":"final","output":"9","model":"example","usage":{"input_tokens":12,"output_tokens":1},"cost":0.0001}
```

On a known failure send a single `error` terminal message and exit normally. The example below requests a two-second delay. Use `rate_limited` only when the provider actually throttled a request. Other error codes count as agent failures.

```jsonl
{"type":"error","code":"rate_limited","message":"Provider returned 429","retry_after":2,"cost":0}
```

- Keep stdout for protocol messages. A diagnostic line on stdout, a duplicate terminal message or an unmatched result invalidates the exchange. A nonzero exit is a crash even after an answer.
- Standard output has a 1 MiB limit per attempt. The runner drains stderr and records at most the first 8 KiB. Treat traces as private even after redaction.
- Unknown steps and usage remain missing. Do not invent tool events or supply private reasoning. Explicit zero usage is distinct from missing usage.
- On timeout or interruption, the runner stops the local process group. Use [trusted code](../SECURITY.md).
