"""Quick execution-accuracy scorer (Track C/D sanity scoring; Track B owns the official one).

A prediction is correct when its SQL runs and returns the same result as the gold SQL
on the example's SQLite database:

* rows are compared as tuples; floats are rounded to 6 decimals and ``1 == 1.0``;
* if the gold query has a top-level ``ORDER BY`` the row lists must match in order,
  otherwise they are compared as multisets (duplicates matter);
* errors, timeouts, empty and missing predictions are wrong;
* examples whose *gold* SQL fails are counted as ``gold_error`` and excluded from
  the denominator (``n_scored``); gold timeouts are counted apart from gold SQL errors,
  and gold gets its own, longer timeout (``gold_timeout_s``, default 4x ``timeout_s``);
* a missing or unreadable database is not a gold error: ``score`` raises
  ``MissingDatabaseError`` before running anything, unless ``allow_missing_db=True``,
  in which case those rows are counted as ``db_missing`` (also outside ``n_scored``).

Columns are not reordered, so this is stricter than (never more lenient than) the
Spider test-suite metric, which accepts column permutations.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple, Union

from t2s.formats import ExampleRow, PredictionRow, resolve_db_path

TIMEOUT_ERROR = "timeout"
MISSING_ERROR = "missing"
EMPTY_ERROR = "empty"
DB_MISSING_ERROR = "db_missing"
GOLD_TIMEOUT_FACTOR = 4.0  # default gold timeout = this x the prediction timeout
FLOAT_DIGITS = 6
_PROGRESS_STEPS = 10_000  # VM instructions between deadline checks


def _decode(value: bytes) -> str:
    """Decode TEXT values as UTF-8, replacing undecodable bytes (some BIRD DBs have them)."""
    return value.decode("utf-8", errors="replace")


def _deny_attach(action: int, *_args: Any) -> int:
    """sqlite3 authorizer: forbid ATTACH/DETACH (an ATTACH could create files)."""
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def execute(
    db_file: Union[str, Path], sql: str, timeout_s: float = 30.0
) -> Tuple[Optional[List[tuple]], Optional[str]]:
    """Run ``sql`` read-only on ``db_file``; return ``(rows, None)`` or ``(None, error)``.

    The error is ``"timeout"`` when the query exceeds ``timeout_s`` seconds, otherwise
    ``"<ExceptionClass>: <message>"``. Never raises.
    """
    path = Path(db_file)
    if not path.is_file():
        return None, f"FileNotFoundError: SQLite file not found: {path}"
    deadline = time.monotonic() + timeout_s
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.text_factory = _decode
        conn.set_authorizer(_deny_attach)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_STEPS)
        rows = conn.execute(sql).fetchall()
        return [tuple(r) for r in rows], None
    except Exception as exc:  # any failure (syntax, missing table, interrupt, ...) is an error
        if time.monotonic() > deadline and "interrupt" in str(exc).lower():
            return None, TIMEOUT_ERROR
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _norm_value(v: Any) -> Any:
    """Round floats to FLOAT_DIGITS; ints stay ints (1 == 1.0 already holds in Python)."""
    if isinstance(v, float):
        return round(v, FLOAT_DIGITS)
    return v


def _norm_rows(rows: Sequence[Sequence[Any]]) -> List[tuple]:
    return [tuple(_norm_value(v) for v in row) for row in rows]


def results_match(gold_rows: Sequence[Sequence[Any]], pred_rows: Sequence[Sequence[Any]], ordered: bool) -> bool:
    """True if the two result sets are equal (as lists if ``ordered``, else as multisets)."""
    gold, pred = _norm_rows(gold_rows), _norm_rows(pred_rows)
    if len(gold) != len(pred):
        return False
    if ordered:
        return gold == pred
    return Counter(gold) == Counter(pred)


_ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)


def _top_level_text(sql: str) -> str:
    """``sql`` with string literals, quoted identifiers, comments and parenthesised parts blanked."""
    out: List[str] = []
    depth, i, n = 0, 0, len(sql)
    while i < n:
        c = sql[i]
        if c in "'\"`[":
            close = "]" if c == "[" else c
            j = sql.find(close, i + 1)
            while j != -1 and close != "]" and j + 1 < n and sql[j + 1] == close:  # doubled quote
                j = sql.find(close, j + 2)
            i = n if j == -1 else j + 1
            out.append(" ")
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j == -1 else j + 1
            out.append(" ")
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
            continue
        if c == "(":
            depth += 1
            out.append(" ")
        elif c == ")":
            depth = max(depth - 1, 0)
            out.append(" ")
        else:
            out.append(c if depth == 0 else " ")
        i += 1
    return "".join(out)


def needs_order(gold_sql: str) -> bool:
    """True iff the gold query has a top-level ORDER BY (sqlglot; regex fallback)."""
    try:
        import sqlglot
        from sqlglot import exp

        node = sqlglot.parse_one(gold_sql, read="sqlite")
        while True:
            if node.args.get("order") is not None:
                return True
            if isinstance(node, exp.Subquery):  # "(SELECT ... ORDER BY x)"
                node = node.this
                continue
            return False
    except Exception:  # sqlglot missing or cannot parse: scan the outermost query
        return _ORDER_BY_RE.search(_top_level_text(gold_sql)) is not None


class MissingDatabaseError(FileNotFoundError):
    """Some examples' SQLite files are missing or unreadable (wrong data root, not downloaded)."""


def check_database(db_file: Union[str, Path]) -> Optional[str]:
    """None if ``db_file`` is a readable SQLite database, else the error text."""
    _rows, err = execute(db_file, "SELECT count(*) FROM sqlite_master", timeout_s=30.0)
    return err


@dataclass
class ScoreReport:
    """Execution-accuracy result. ``accuracy = correct / n_scored``.

    ``n_scored`` excludes gold errors (SQL errors and timeouts) and missing databases.
    """

    n: int
    n_scored: int
    correct: int
    accuracy: float
    per_row: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def n_db_missing(self) -> int:
        """Rows whose database was missing or unreadable (only with ``allow_missing_db``)."""
        return sum(1 for r in self.per_row if _is_db_missing(r["gold_error"]))

    @property
    def n_gold_timeout(self) -> int:
        """Rows whose gold SQL timed out (part of ``n_gold_error``)."""
        return sum(1 for r in self.per_row if r["gold_error"] == TIMEOUT_ERROR)

    @property
    def n_gold_error(self) -> int:
        """Rows whose gold SQL failed on a readable database (SQL errors + timeouts)."""
        return self.n - self.n_scored - self.n_db_missing

    def by_group(self, key_fn: Callable[[Dict[str, Any]], Hashable]) -> Dict[Hashable, Tuple[int, int]]:
        """``{group: (correct, n_scored)}`` over scored rows; ``key_fn`` gets a per_row dict."""
        out: Dict[Hashable, Tuple[int, int]] = {}
        for row in self.per_row:
            if row["gold_error"] is not None:
                continue
            key = key_fn(row)
            c, n = out.get(key, (0, 0))
            out[key] = (c + int(row["correct"]), n + 1)
        return out


def select_predictions(preds: Sequence[PredictionRow], attempt: str = "first") -> Dict[str, PredictionRow]:
    """Pick one prediction per id: ``"first"`` = attempt 0, ``"best"`` = highest attempt.

    Among rows with the same id and attempt, the first one in the file wins.
    """
    if attempt not in ("first", "best"):
        raise ValueError(f"attempt must be 'first' or 'best', got {attempt!r}")
    chosen: Dict[str, PredictionRow] = {}
    for p in preds:
        if attempt == "first":
            if p.attempt == 0 and p.id not in chosen:
                chosen[p.id] = p
        elif p.id not in chosen or p.attempt > chosen[p.id].attempt:
            chosen[p.id] = p
    return chosen


def _is_db_missing(err: Optional[str]) -> bool:
    return err is not None and err.startswith(DB_MISSING_ERROR)


def score(
    examples: Sequence[ExampleRow],
    preds: Sequence[PredictionRow],
    data_root: Optional[str] = None,
    timeout_s: float = 30.0,
    attempt: str = "first",
    progress: Optional[Callable[[int, int], None]] = None,
    gold_timeout_s: Optional[float] = None,
    allow_missing_db: bool = False,
) -> ScoreReport:
    """Score ``preds`` against ``examples`` by execution; see the module docstring.

    Every database is checked first: if any is missing or unreadable this raises
    ``MissingDatabaseError`` unless ``allow_missing_db``. ``progress(done, total)`` is
    called after each example if given.
    """
    ids = [ex.id for ex in examples]
    dupes = sorted(i for i, c in Counter(ids).items() if c > 1)
    if dupes:
        raise ValueError(f"duplicate example ids: {', '.join(dupes[:5])}")
    chosen = select_predictions(preds, attempt)
    if gold_timeout_s is None:
        gold_timeout_s = timeout_s * GOLD_TIMEOUT_FACTOR

    db_files = [resolve_db_path(ex.db_path, data_root) for ex in examples]
    db_errors = {f: check_database(f) for f in dict.fromkeys(db_files)}
    bad = {f: e for f, e in db_errors.items() if e is not None}
    if bad and not allow_missing_db:
        n_rows = sum(1 for f in db_files if f in bad)
        shown = "; ".join(f"{f}: {e}" for f, e in list(bad.items())[:3])
        raise MissingDatabaseError(
            f"{len(bad)} database(s) missing or unreadable ({n_rows} example(s)); "
            f"check --data-root or download them. e.g. {shown}"
        )

    per_row: List[Dict[str, Any]] = []
    for k, (ex, db_file) in enumerate(zip(examples, db_files), start=1):
        if db_file in bad:
            gold_rows, gold_err = None, f"{DB_MISSING_ERROR}: {bad[db_file]}"
        else:
            gold_rows, gold_err = execute(db_file, ex.gold_sql, gold_timeout_s)
        pred_err: Optional[str] = None
        correct = False
        if gold_err is None:
            pred = chosen.get(ex.id)
            if pred is None:
                pred_err = MISSING_ERROR
            elif not pred.pred_sql.strip():
                pred_err = EMPTY_ERROR
            else:
                pred_rows, pred_err = execute(db_file, pred.pred_sql, timeout_s)
                if pred_err is None:
                    correct = results_match(gold_rows, pred_rows, needs_order(ex.gold_sql))
        per_row.append({"id": ex.id, "correct": correct, "pred_error": pred_err, "gold_error": gold_err})
        if progress is not None:
            progress(k, len(examples))

    n_scored = sum(1 for r in per_row if r["gold_error"] is None)
    n_correct = sum(1 for r in per_row if r["correct"])
    return ScoreReport(
        n=len(per_row),
        n_scored=n_scored,
        correct=n_correct,
        accuracy=n_correct / n_scored if n_scored else 0.0,
        per_row=per_row,
    )


def error_kind(err: Optional[str]) -> Optional[str]:
    """Coarse error label: None, timeout, missing, empty, db_missing, or the exception class."""
    if err is None or err in (TIMEOUT_ERROR, MISSING_ERROR, EMPTY_ERROR):
        return err
    if _is_db_missing(err):
        return DB_MISSING_ERROR
    return err.split(":", 1)[0]
