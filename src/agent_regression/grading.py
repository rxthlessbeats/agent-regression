"""Deterministic grading shared by every benchmark and report."""

import re
from decimal import Decimal, InvalidOperation, getcontext
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_DECIMAL = re.compile(r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_GSM8K = re.compile(r"#### (\-?[0-9\.\,]+)")


class Grader(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    name: Literal["text", "numeric", "gsm8k-original"]
    version: Literal[1] = 1
    tolerance: float = Field(default=1e-6, ge=0)

    def extract(self, answer: str) -> str | None:
        if self.name == "text":
            return answer.strip()
        if self.name == "gsm8k-original":
            found = _GSM8K.search(answer)
            return found[1].replace(",", "") if found else None
        last = None
        for match in _DECIMAL.finditer(answer):
            last = match[0]
        if not last:
            return None
        number = last.replace(",", "")
        try:
            if abs(Decimal(number).adjusted()) <= getcontext().Emax:
                return number
        except InvalidOperation:
            pass
        return None

    def grade(self, output: str, references: list[str]) -> dict:
        actual = self.extract(output)
        expected = [self.extract(value) for value in references]
        if not expected or any(value is None or not value for value in expected):
            raise ValueError(f"reference does not match {self.name} grader")
        if self.name == "numeric" and actual is not None:
            correct = any(
                abs(Decimal(actual) - Decimal(value)) <= Decimal(str(self.tolerance))
                for value in expected
            )
        else:
            correct = actual in expected
        return {"correct": correct, "extracted": actual, "expected": expected}
