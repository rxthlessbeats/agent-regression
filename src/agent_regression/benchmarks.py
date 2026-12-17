"""Resolve benchmark data once, before the first agent is started."""

import csv
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .grading import Grader

GSM8K = ("gsm8k/test", "gsm8k/aflow-test")
REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data/test.jsonl"
OFFICIAL = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
AFLOW = "2b8372f7b81d842fea01efb66193152b42506e2b23c890c3d90d2aef228dd788"
FILE_LIMIT = 32 * 1024 * 1024


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(data) -> str:
    return _hash(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())


def _cache(name: str) -> Path:
    if name not in GSM8K:
        raise ValueError("only GSM8K datasets need preparation")
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "agent-regression" / f"{name.replace('/', '-')}.jsonl"


def _verify(name: str, content: bytes) -> str:
    digest = _hash(content)
    if digest != OFFICIAL and not (name == GSM8K[1] and digest == AFLOW):
        raise ValueError(f"{name}: unexpected SHA-256, use the pinned data or import a custom file")
    return digest


def prepare(name: str, source: Path | None) -> Path:
    """The only operation that may download a dataset."""
    target = _cache(name)
    if source is None and target.is_file():
        _verify(name, target.read_bytes())
        return target
    with source.open("rb") if source else urllib.request.urlopen(URL, timeout=30) as stream:
        content = stream.read(2 * 1024 * 1024)
    _verify(name, content)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(content)
    os.replace(temp.name, target)
    return target


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    grader: Grader
    sample: int | None = Field(default=None, gt=0)
    id_column: str = "id"
    question_column: str = "question"
    answer_columns: list[str] = Field(default_factory=lambda: ["answers"], min_length=1)
    files_column: str = "files"


class Task(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str = Field(min_length=1, max_length=256)
    question: str = Field(min_length=1, max_length=256_000)
    answers: list[str] = Field(min_length=1)
    files: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("id", "question")
    @classmethod
    def nonblank(cls, text):
        if not text.strip() or "\0" in text:
            raise ValueError("empty or invalid string")
        return text

    @field_validator("id")
    @classmethod
    def printable(cls, text):
        if not text.isprintable() or text != text.strip():
            raise ValueError("IDs must be printable and have no surrounding whitespace")
        return text


def _file(root: Path, name: str) -> Path:
    parts = name.split("/")
    if "\\" in name or ":" in name or "\0" in name or any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"unsafe attachment path: {name!r}")
    path = root
    for part in parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"symlink attachment: {name}")
    if not path.is_file() or path.stat().st_size > FILE_LIMIT:
        raise ValueError(f"attachment missing, not regular or larger than 32 MiB: {name}")
    return path


def _file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass
class Benchmark:
    tasks: dict[str, Task]
    root: Path
    source_hash: str
    file_hashes: dict[str, str]

    def identity(self) -> dict[str, str]:
        return {
            task.id: fingerprint(
                [
                    task.question,
                    sorted(task.answers),
                    [(name, self.file_hashes[name]) for name in task.files],
                ]
            )
            for task in self.tasks.values()
        }

    def selection_hash(self) -> str:
        return _hash(
            "".join(_hash(t.question.encode()) + "\n" for t in self.tasks.values()).encode()
        )

    def stage(self, task: Task, directory: Path) -> None:
        for name in task.files:
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_file(self.root, name), target)
            if _file_hash(target) != self.file_hashes[name]:
                raise ValueError(f"attachment changed during evaluation: {name}")
            target.chmod(0o444)


def _gsm_rows(data: bytes, digest: str, name: str):
    exclusion = set()
    if name == GSM8K[1] and digest == OFFICIAL:
        index = Path(__file__).with_name("aflow-selection.txt")
        exclusion = {int(x) for x in index.read_text().split()}
    for i, line in enumerate(data.splitlines()):
        if i in exclusion:
            continue
        row = json.loads(line)
        answer = "#### " + row["answer"].rsplit("#### ", 1)[-1]
        yield Task(id=row.get("id", f"gsm8k-test-{i}"), question=row["question"], answers=[answer])


def _answers(value) -> list[str]:
    items = value if isinstance(value, list) else [value]
    references = []
    for item in items:
        if isinstance(item, Decimal) and abs(item.as_tuple().exponent) <= 256_000:
            references.append(format(item, "f"))
        elif type(item) in (str, int) and str(item).strip():
            references.append(str(item))
        else:
            raise ValueError("missing or invalid reference")
    return references


def _task(row, spec: Dataset, is_csv: bool) -> Task:
    if not isinstance(row, dict) or None in row:
        raise ValueError("expected one record with named columns")
    answers = []
    for key in spec.answer_columns:
        value = row[key]
        if is_csv and value == "" and len(spec.answer_columns) > 1:
            continue
        answers.extend(_answers(value))
    files = row.get(spec.files_column, [])
    if isinstance(files, str):
        if not files:
            files = []
        elif is_csv and files.lstrip().startswith("["):
            files = json.loads(files)
        else:
            files = [files]
    key = row[spec.id_column]
    return Task(
        id=str(key) if type(key) is int else key,
        question=row[spec.question_column],
        answers=answers,
        files=files,
    )


def _custom_rows(path: Path, spec: Dataset):
    if path.suffix.lower() not in {".jsonl", ".csv"}:
        raise ValueError("use a .jsonl or .csv dataset")
    is_csv = path.suffix.lower() == ".csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if is_csv:
            rows = csv.DictReader(stream, strict=True)
            names = rows.fieldnames or []
            if len(set(names)) != len(names):
                raise ValueError(f"{path}: duplicate CSV column")
        else:
            rows = stream
        for i, raw in enumerate(rows, 2 if is_csv else 1):
            try:
                yield _task(raw if is_csv else json.loads(raw, parse_float=Decimal), spec, is_csv)
            except ValidationError as exc:
                detail = exc.errors(include_input=False)[0]
                raise ValueError(f"{path}:{i}: {detail['loc'][0]}: {detail['msg']}") from exc
            except KeyError as exc:
                raise ValueError(f"{path}:{i}: missing column {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc


def load_benchmark(spec: Dataset) -> Benchmark:
    name = spec.name
    root = Path.cwd()
    if name == "demo":
        rows = (
            Task(id=f"{n:02}", question=f"{n} + {n + 1}?", answers=[str(2 * n + 1)])
            for n in range(1, 11)
        )
        digest = "demo-v1"
    elif name in GSM8K:
        path = _cache(name)
        if not path.exists():
            raise ValueError(f"missing {name}, run 'agent-regression prepare {name}' first")
        content = path.read_bytes()
        digest = _verify(name, content)
        rows = _gsm_rows(content, digest, name)
    else:
        path = Path(name)
        root = path.resolve().parent
        digest = _file_hash(path)
        rows = _custom_rows(path, spec)

    tasks, files = {}, {}
    for task in rows:
        if task.id in tasks:
            raise ValueError(f"duplicate task ID: {task.id}")
        if len(task.files) != len(set(task.files)):
            raise ValueError(f"task {task.id}: duplicate attachment")
        if any(not spec.grader.extract(a) for a in task.answers):
            raise ValueError(f"task {task.id}: invalid {spec.grader.name} reference")
        for filename in task.files:
            if filename not in files:
                file = _file(root, filename)
                if file.samefile(name):
                    raise ValueError("the dataset cannot be its own attachment")
                files[filename] = _file_hash(file)
        tasks[task.id] = task
    if not tasks:
        raise ValueError("empty benchmark")
    if spec.sample:
        if spec.sample > len(tasks):
            raise ValueError("sample exceeds benchmark size")
        subset = sorted(tasks.values(), key=lambda t: (_hash(t.question.encode()), t.id))[
            : spec.sample
        ]
        tasks = {t.id: t for t in subset}
    return Benchmark(tasks, root, digest, files)
