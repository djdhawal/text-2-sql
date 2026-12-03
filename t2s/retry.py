"""Execute-and-retry (Track D): pure helpers, no torch needed.

A first-attempt prediction is run on its own database, never alongside the gold SQL. If it
fails (an SQL error, a timeout, or an empty ``pred_sql``), the model gets one more try from a
retry prompt: the shared v1 prompt with the failed SQL and the SQLite error inserted before
``### SQL``. The retry is written as an ``attempt: 1`` row; ``scripts/evaluate.py`` then
reports ``<model>`` (attempt 0) and ``<model> +retry`` (highest attempt per id).

Using the gold SQL to decide what to retry would leak the answer, so only the prediction is
executed. A prediction that runs but returns the wrong rows is never retried: without the
gold result there is no way to tell. ``too_many_rows`` is not retried either (the harness only
counts it wrong when gold returns fewer rows, which we cannot know here).

Retry prompt (``RETRY_PROMPT_VERSION`` = ``retry-v1``)::

    ### SQLite database schema
    {schema_text}

    ### Question
    {question}

    ### Previous SQL
    {failed sql, or "(none)"}

    ### Error
    {sqlite error without the exception class}

    ### SQL
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from t2s.evaluation import TOO_MANY_ROWS_ERROR, run_query
from t2s.exec_eval import TIMEOUT_ERROR
from t2s.formats import ExampleRow, PredictionRow, resolve_db_path
from t2s.generation import SQL_HEADER, build_input

RETRY_PROMPT_VERSION = "retry-v1"
EMPTY_FAILURE = "empty"
MAX_ERROR_CHARS = 300
DEFAULT_EXEC_TIMEOUT_S = 30.0
DEFAULT_MAX_ROWS = 100_000  # same cap as the harness; more rows is not treated as a failure


@dataclass(frozen=True)
class Failure:
    """Why a first attempt is retried. ``kind``: ``error``, ``timeout`` or ``empty``."""

    kind: str
    message: str  # text shown to the model under "### Error"
    raw: str      # the error as returned by run_query ("" for empty)


def describe_error(err: str, timeout_s: float) -> str:
    """Error text for the prompt: no exception class, one line, at most MAX_ERROR_CHARS."""
    if err == TIMEOUT_ERROR:
        return f"the query did not finish within {timeout_s:g} seconds"
    msg = err.split(": ", 1)[1] if ": " in err.split("\n", 1)[0] else err
    msg = " ".join(msg.split())
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return msg


def check_prediction(pred_sql: str, db_file: Union[str, Path],
                     timeout_s: float = DEFAULT_EXEC_TIMEOUT_S,
                     max_rows: int = DEFAULT_MAX_ROWS) -> Optional[Failure]:
    """Run ``pred_sql`` read-only on ``db_file``. ``None`` if it runs, else the ``Failure``."""
    if not pred_sql.strip():
        return Failure(EMPTY_FAILURE, "no SQL query was produced", "")
    _rows, err, _secs = run_query(db_file, pred_sql, timeout_s, max_rows)
    if err is None or err == TOO_MANY_ROWS_ERROR:
        return None
    if err.startswith("FileNotFoundError: SQLite file not found"):
        raise FileNotFoundError(err.split(": ", 1)[1])
    kind = "timeout" if err == TIMEOUT_ERROR else "error"
    return Failure(kind, describe_error(err, timeout_s), err)


def build_retry_input(schema_text: str, question: str, failed_sql: str, error_message: str) -> str:
    """The v1 prompt with ``### Previous SQL`` and ``### Error`` sections before ``### SQL``."""
    prompt = build_input(schema_text, question, "sql")
    if not prompt.endswith(SQL_HEADER):
        raise ValueError("shared prompt no longer ends with '### SQL\\n'; update t2s.retry")
    previous = failed_sql.strip() or "(none)"
    return (prompt[: -len(SQL_HEADER)]
            + "### Previous SQL\n" + previous + "\n\n"
            + "### Error\n" + error_message.strip() + "\n\n"
            + SQL_HEADER)


def first_attempts(preds: Iterable[PredictionRow]) -> Dict[str, PredictionRow]:
    """{id: attempt-0 row}; the first one in the file wins. Raises if any row has attempt > 0."""
    out: Dict[str, PredictionRow] = {}
    for p in preds:
        if p.attempt != 0:
            raise ValueError(f"prediction file already has retries (id {p.id}, attempt {p.attempt}); "
                             "pass a file with attempt-0 rows only")
        out.setdefault(p.id, p)
    return out


def find_failures(
    examples: Sequence[ExampleRow], first: Dict[str, PredictionRow],
    data_root: Optional[str] = None, timeout_s: float = DEFAULT_EXEC_TIMEOUT_S, workers: int = 8,
) -> Dict[str, Failure]:
    """{id: Failure} for every example whose first attempt fails. Examples without a prediction
    are skipped (the harness already counts them wrong). Runs queries on ``workers`` threads
    (sqlite3 releases the GIL while a query runs)."""
    todo = [ex for ex in examples if ex.id in first]

    def one(ex: ExampleRow) -> Tuple[str, Optional[Failure]]:
        return ex.id, check_prediction(first[ex.id].pred_sql, resolve_db_path(ex.db_path, data_root), timeout_s)

    if workers <= 1:
        results = [one(ex) for ex in todo]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, todo))
    return {i: f for i, f in results if f is not None}


def merge_attempts(examples: Sequence[ExampleRow], first: Dict[str, PredictionRow],
                   retried_sql: Dict[str, str], model_name: str) -> List[PredictionRow]:
    """Every attempt-0 row (example order), then one attempt-1 row per retried id (same order)."""
    rows = [PredictionRow(id=ex.id, pred_sql=first[ex.id].pred_sql, model_name=model_name, attempt=0)
            for ex in examples if ex.id in first]
    rows += [PredictionRow(id=ex.id, pred_sql=retried_sql[ex.id], model_name=model_name, attempt=1)
             for ex in examples if ex.id in retried_sql]
    return rows


def summarize(failures: Dict[str, Failure], first: Dict[str, PredictionRow], retried_sql: Dict[str, str],
              after: Dict[str, Optional[Failure]]) -> Dict[str, object]:
    """Counts for the run log and the report (no gold involved): what was retried and whether the
    new SQL runs. ``after`` maps retried ids to the check of the new SQL (None = runs)."""
    return {
        "retry_prompt_version": RETRY_PROMPT_VERSION,
        "predictions": len(first),
        "retried": len(failures),
        "retried_by_kind": dict(Counter(f.kind for f in failures.values())),
        "retried_by_error": dict(Counter(_error_label(f) for f in failures.values()).most_common()),
        "retry_same_sql": sum(1 for i, s in retried_sql.items()
                              if " ".join(s.split()) == " ".join(first[i].pred_sql.split())),
        "retry_runs": sum(1 for i in retried_sql if i in after and after[i] is None),
        "retry_still_fails_by_kind": dict(Counter(f.kind for f in after.values() if f is not None)),
    }


def _error_label(f: Failure) -> str:
    """Coarse label: ``no such column``, ``syntax error``, ``timeout``, ``empty``, ..."""
    if f.kind != "error":
        return f.kind
    msg = f.message.lower()
    for label in ("no such column", "no such table", "ambiguous column", "no such function",
                  "misuse of aggregate"):
        if label in msg:
            return label
    if "syntax error" in msg or "incomplete input" in msg or "unrecognized token" in msg:
        return "syntax error"
    return f.raw.split(":", 1)[0] or "other"


__all__ = [
    "RETRY_PROMPT_VERSION", "Failure", "describe_error", "check_prediction", "build_retry_input",
    "first_attempts", "find_failures", "merge_attempts", "summarize",
]
