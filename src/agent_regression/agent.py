"""Validate an adapter, then own its process until the exchange is complete."""

import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

MAX_OUTPUT = 1024 * 1024
MAX_STDERR = 8192
_SECRET = re.compile(
    r"(?i)(?:api[_-]?key|secret(?:[_-](?:access[_-])?key)?|password|authorization|token)\b"
)
_INLINE = re.compile(
    r"(?i)(?:bearer\s+|(?:api[_-]?key|password|secret|token)\s*[:=]\s*)[^\s,;]+"
    r"|(?:sk-|ghp_)[a-zA-Z0-9_-]{12,}"
)


def redact(value):
    """Best effort for diagnostics and observable events. Never log the environment."""
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _SECRET.search(key) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        for key, secret in os.environ.items():
            if len(secret) >= 6 and _SECRET.search(key):
                value = value.replace(secret, "[redacted]")
        return _INLINE.sub("[redacted]", value)
    return value


class Agent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    name: str = Field(min_length=1)
    protocol: Literal["stdio-jsonl-v1"]
    command: list[str] = Field(min_length=1)
    revision: str | None = None
    model: str | None = None
    tools: list[str] | None = None
    budget: dict[str, int | float] | None = None

    @classmethod
    def load(cls, path: Path) -> "Agent":
        try:
            agent = cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: invalid YAML") from exc
        args = agent.command
        if not agent.name.strip() or not args[0].strip() or any("\x00" in a for a in args):
            raise ValueError("agent name and command must be valid nonempty strings")
        fields = agent.model_dump()
        if redact(fields) != fields or any(a.startswith("-") and _SECRET.search(a) for a in args):
            raise ValueError("do not put credentials in the agent manifest")
        root = path.absolute().parent
        executable = root / args[0] if "/" in args[0] else args[0]
        found = shutil.which(str(executable))
        if not found:
            raise ValueError(f"command not executable: {args[0]}")
        args[0] = str(Path(found).absolute())
        for i, arg in enumerate(args[1:], 1):
            if not arg or arg.startswith("-") or len(arg) > 4096:
                continue
            candidate = root / arg
            if candidate.is_file() or candidate.is_dir():
                args[i] = str(candidate)
            elif arg.startswith(("./", "../")) or (i == 1 and arg.endswith((".py", ".sh", ".js"))):
                raise ValueError(f"command path does not exist: {arg}")
        return agent

    def fingerprint(self) -> str:
        digest = hashlib.sha256(self.model_dump_json().encode())
        for arg in self.command:
            if arg.startswith("/") and Path(arg).is_file():
                with Path(arg).open("rb") as src:
                    digest.update(hashlib.file_digest(src, "sha256").digest())
        return digest.hexdigest()


class Terminal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    model: str | None = None
    usage: dict[str, Annotated[int, Field(ge=0)]] | None = None
    cost: float | None = Field(default=None, ge=0)


class Final(Terminal):
    type: Literal["final"]
    output: str


class Failure(Terminal):
    type: Literal["error"]
    code: str = Field(min_length=1)
    message: str | None = None
    retry_after: float | None = Field(default=None, ge=0)


class Observation(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    type: Literal["event"]
    kind: str = Field(min_length=1)
    call_id: str | None = None


_MESSAGE = TypeAdapter(Annotated[Final | Failure | Observation, Field(discriminator="type")])


@dataclass
class Exchange:
    status: str
    terminal: Final | Failure | None = None
    events: list[dict] = field(default_factory=list)
    stderr: str = ""
    reason: str | None = None


def _parse(stdout: bytes, stderr: bytes, exit_code: int, stopped: str | None) -> Exchange:
    outcome = Exchange("completed", stderr=stderr.decode("utf-8", errors="replace"))
    calls = set()
    try:
        for line in stdout.splitlines():
            if outcome.terminal:
                raise ValueError("message after a terminal message")
            msg = _MESSAGE.validate_json(line)
            if isinstance(msg, Observation):
                if msg.kind == "tool_call":
                    if not msg.call_id or msg.call_id in calls:
                        raise ValueError("missing or duplicate tool call ID")
                    calls.add(msg.call_id)
                elif msg.kind == "tool_result":
                    if msg.call_id not in calls:
                        raise ValueError("unmatched tool result")
                    calls.remove(msg.call_id)
                event = msg.model_dump(exclude_none=True)
                # Extra event payloads can contain non-finite numbers even in strict mode.
                json.dumps(event, allow_nan=False)
                outcome.events.append(event)
            else:
                outcome.terminal = msg
        if not outcome.terminal:
            raise ValueError("missing terminal message")
        if calls and isinstance(outcome.terminal, Final):
            raise ValueError("missing tool result")
        if isinstance(outcome.terminal, Failure):
            outcome.status = (
                "rate_limited" if outcome.terminal.code == "rate_limited" else "agent_error"
            )
            outcome.reason = outcome.terminal.message or outcome.terminal.code
    except ValidationError:
        outcome.status, outcome.reason = "invalid_output", "invalid JSONL message"
    except ValueError as exc:
        outcome.status, outcome.reason = "invalid_output", str(exc)
    if stopped:
        outcome.status = stopped
        outcome.reason = "output limit exceeded" if stopped == "invalid_output" else stopped
    elif exit_code:
        outcome.status, outcome.reason = "crash", f"exit code {exit_code}"
    return outcome


def exchange(
    agent: Agent, request: dict, directory: Path, timeout: float, cancel: Event
) -> Exchange:
    """Bound both pipes and the entire process group, including inherited pipes."""
    deadline = monotonic() + timeout
    out, err = bytearray(), bytearray()
    stopped = None
    with tempfile.TemporaryFile() as stream, selectors.DefaultSelector() as pipes:
        stream.write((json.dumps(request, ensure_ascii=False) + "\n").encode())
        stream.seek(0)
        proc = subprocess.Popen(
            agent.command,
            stdin=stream,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=directory,
            start_new_session=True,
        )
        try:
            pipes.register(proc.stdout, selectors.EVENT_READ, out)
            pipes.register(proc.stderr, selectors.EVENT_READ, err)
            while pipes.get_map() or proc.poll() is None:
                remaining = deadline - monotonic()
                if remaining <= 0 or cancel.is_set():
                    stopped = "cancelled" if cancel.is_set() else "timeout"
                    break
                if not pipes.get_map():
                    try:
                        proc.wait(timeout=min(remaining, 0.05))
                    except subprocess.TimeoutExpired:
                        continue
                    break
                for key, _ in pipes.select(min(remaining, 0.05)):
                    data = os.read(key.fd, 65536)
                    if not data:
                        pipes.unregister(key.fd)
                    elif key.data is err:
                        err.extend(data[: MAX_STDERR - len(err)])
                    else:
                        out.extend(data)
                if len(out) > MAX_OUTPUT:
                    stopped = "invalid_output"
                    break
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
    return _parse(bytes(out[:MAX_OUTPUT]), bytes(err), proc.returncode, stopped)
