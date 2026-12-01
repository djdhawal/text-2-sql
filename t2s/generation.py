"""Pure helpers for training targets and inference (Track C/D): no torch needed.

Two target formats share the v1 prompt from ``t2s.schema.build_prompt``:

* ``sql``: the prompt as is; the model writes the SQL.
* ``plan_sql`` (exploratory): the prompt ends with ``### Plan`` instead of ``### SQL``;
  the model writes a query plan (a linearized DAG of relational steps, format
  ``PLAN_FORMAT_VERSION``, built by ``scripts/build_plans.py``), then ``### SQL`` and the SQL.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from t2s.formats import ExampleRow
from t2s.schema import build_prompt

TARGET_FORMATS: Tuple[str, ...] = ("sql", "plan_sql")
PLAN_FORMAT_VERSION = "plan-v1"

SQL_HEADER = "### SQL\n"
PLAN_HEADER = "### Plan\n"
_SQL_MARKER_LINE = re.compile(r"^[ \t]*###[ \t]*SQL[ \t]*:?[ \t]*$", re.MULTILINE)


def _check_format(target_format: str) -> None:
    if target_format not in TARGET_FORMATS:
        raise ValueError(f"unknown target format {target_format!r}; expected one of {TARGET_FORMATS}")


def build_input(schema_text: str, question: str, target_format: str) -> str:
    """Model input: the shared prompt, ending in ``### Plan`` instead of ``### SQL`` for plan_sql."""
    _check_format(target_format)
    prompt = build_prompt(schema_text, question)
    if target_format == "sql":
        return prompt
    if not prompt.endswith(SQL_HEADER):
        raise ValueError("shared prompt no longer ends with '### SQL\\n'; update t2s.generation")
    return prompt[: -len(SQL_HEADER)] + PLAN_HEADER


def build_target(gold_sql: str, target_format: str, plan: Optional[str] = None) -> str:
    """Training target: the SQL, or plan + blank line + ``### SQL`` + SQL for plan_sql."""
    _check_format(target_format)
    if target_format == "sql":
        return gold_sql
    if plan is None or not plan.strip():
        raise ValueError("target format 'plan_sql' needs a non-empty plan")
    return plan + "\n\n" + SQL_HEADER + gold_sql


def _strip_fences(text: str) -> str:
    """Drop a leading ```lang fence line and everything from the next ``` on."""
    text = text.strip()
    if text.startswith("```"):
        nl = text.find("\n")
        text = text[nl + 1:] if nl != -1 else ""
    end = text.find("```")
    if end != -1:
        text = text[:end]
    return text


def _cut_at_header(text: str) -> str:
    """Keep the lines before the first line that starts with ``###``."""
    kept = []
    for line in text.split("\n"):
        if line.lstrip().startswith("###"):
            break
        kept.append(line)
    return "\n".join(kept)


def _cut_at_semicolon(text: str) -> str:
    """Cut at the first ``;`` outside quotes/brackets and comments (the ``;`` is dropped)."""
    closers = {"'": "'", '"': '"', "`": "`", "[": "]"}
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in closers:
            end = text.find(closers[c], i + 1)
            if end == -1:
                return text
            i = end + 1
            continue
        if text.startswith("--", i):
            end = text.find("\n", i)
            if end == -1:
                return text
            i = end + 1
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end == -1:
                return text
            i = end + 2
            continue
        if c == ";":
            return text[:i]
        i += 1
    return text


def extract_sql(generated: str, target_format: str) -> str:
    """Pull one SQL statement out of a raw generation. Never raises; returns "" if nothing usable.

    plan_sql: keep only the text after the last ``### SQL`` line ("" if there is none).
    Then: strip code fences, cut at the first line starting with ``###``, cut at the first
    top-level ``;``, and strip whitespace and wrapping backticks.
    """
    try:
        text = generated or ""
        if target_format == "plan_sql":
            markers = list(_SQL_MARKER_LINE.finditer(text))
            if not markers:
                return ""
            text = text[markers[-1].end():]
        elif target_format != "sql":
            return ""
        text = _strip_fences(text)
        text = _cut_at_header(text)
        text = _cut_at_semicolon(text).strip()
        if text.startswith("`"):
            text = text.strip("`").strip()
        return text
    except Exception:  # noqa: BLE001 - a bad generation must never stop a prediction run
        return ""


def read_plans(paths: Iterable[Union[str, Path]]) -> Dict[str, str]:
    """Read ``{"id", "plan"}`` JSONL plan files into {id: plan}. Conflicting duplicates raise."""
    plans: Dict[str, str] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                d = json.loads(line)
                pid, plan = d.get("id"), d.get("plan")
                if not isinstance(pid, str) or not pid or not isinstance(plan, str) or not plan.strip():
                    raise ValueError(f"{path}:{lineno}: plan row needs non-empty string 'id' and 'plan'")
                if plans.get(pid, plan) != plan:
                    raise ValueError(f"{path}:{lineno}: id {pid} has two different plans")
                plans[pid] = plan
    return plans


def filter_planned(rows: Sequence[ExampleRow], plans: Dict[str, str]) -> Tuple[List[ExampleRow], int]:
    """Keep rows that have a plan (order kept). Returns (kept, n_no_plan)."""
    kept = [r for r in rows if r.id in plans]
    return kept, len(rows) - len(kept)


def length_sorted_batches(
    lengths: Sequence[int], batch_size: int, max_tokens: Optional[int] = None
) -> List[List[int]]:
    """Group indices into batches, longest first, so each batch pads little.

    A batch holds at most ``batch_size`` items and, if ``max_tokens`` is set, at most
    ``max_tokens`` padded prompt tokens (items x longest); a single item always fits.
    Every index appears exactly once; callers restore input order themselves.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: List[List[int]] = []
    current: List[int] = []
    for i in order:
        longest = lengths[current[0]] if current else lengths[i]
        too_many = len(current) >= batch_size
        too_big = max_tokens is not None and (len(current) + 1) * longest > max_tokens
        if current and (too_many or too_big):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


__all__ = [
    "TARGET_FORMATS", "PLAN_FORMAT_VERSION", "build_input", "build_target", "extract_sql",
    "read_plans", "filter_planned", "length_sorted_batches",
]
