"""Run one trusted, already selected DMRL workflow or a single-call baseline."""

import asyncio
import contextlib
import json
import sys
from pathlib import Path


async def answer(question, selected):
    from dmrl.aflow import load_workflow
    from dmrl.models import create_llm_instance

    settings = {"role": "executor", "dataset": "gsm8k"}
    if selected == "--baseline":
        executor = create_llm_instance(settings)
        output = await executor(question)
        cost = executor.get_usage_summary()["total_cost"]
    else:
        path = Path(selected)
        workflow = load_workflow(path.parent if path.is_file() else path)
        agent = workflow(name="selected", llm_config=settings, dataset="gsm8k")
        output, cost = await agent(question)
        executor = getattr(agent, "_executor", None)
    result = {"type": "final", "output": str(output), "cost": cost}
    if executor is not None:
        stats = executor.get_usage_summary()
        result["usage"] = {k: stats[k] for k in ("input_tokens", "output_tokens") if k in stats}
    return result


if __name__ == "__main__":
    task = json.loads(input())
    try:
        with contextlib.redirect_stdout(sys.stderr):
            response = asyncio.run(answer(task["question"], sys.argv[1]))
    except Exception as exc:
        status = getattr(exc, "status_code", None) or getattr(
            getattr(exc, "response", None), "status_code", None
        )
        if status != 429:
            raise
        response = {"type": "error", "code": "rate_limited"}
    print(json.dumps(response))
