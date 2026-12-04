"""Official execution-accuracy evaluation (Track B).

Every number in the results table comes from this module. A prediction is **correct**
(``ex``) when its SQL runs and returns the same result as the gold SQL on the example's
SQLite database, under the Spider execution-match rule (as in taoyds/test-suite-sql-eval):

* same number of rows and columns;
* columns may be permuted: the prediction matches if *some* reordering of its columns
  makes the results equal (``SELECT name, age`` matches ``SELECT age, name``);
* rows are compared as multisets (duplicates matter), or as ordered lists when the gold
  query has a top-level ``ORDER BY``;
* two empty results match;
* floats are rounded to 6 decimals and ``1 == 1.0`` (so float noise from a different
  but equivalent computation does not count as wrong).

For comparison with the BIRD leaderboard, ``ex_bird`` is also recorded for every row: the
official BIRD rule, ``set(pred_rows) == set(gold_rows)`` with no rounding, no column
reordering and no ordering. Report it for BIRD dev only.

Failure handling:

* a prediction that errors, times out, returns more than ``max_rows`` rows, is empty
  (``pred_sql == ""``) or is missing from the prediction file is wrong;
* the prediction timeout is relative to the gold query:
  ``max(pred_timeout_s, pred_timeout_factor x gold time)``, so a prediction as slow as
  a slow gold query is not penalised, whatever machine runs the evaluation;
* an example whose gold SQL errors or times out (``gold_timeout_s``) is **excluded** from
  the denominator for every system and listed in the report (``gold_error``);
* a missing or unreadable database stops the evaluation unless ``allow_missing_db``.

Gold SQL runs once per example and is compared against every system's prediction, and
examples are spread over worker processes.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from t2s.exec_eval import (
    DB_MISSING_ERROR, EMPTY_ERROR, MISSING_ERROR, TIMEOUT_ERROR, MissingDatabaseError,
    _decode, _deny_attach, check_database, error_kind, needs_order,
)
from t2s.formats import ExampleRow, PredictionRow, resolve_db_path

TOO_MANY_ROWS_ERROR = "too_many_rows"
FLOAT_DIGITS = 6
MAX_PERMUTATIONS = 10_000  # column permutations tried before giving up (wrong)
_PROGRESS_STEPS = 10_000

__all__ = [
    "EvalConfig", "SystemResult", "evaluate", "run_query", "spider_match", "bird_match",
    "select_attempt", "error_kind", "MissingDatabaseError", "TOO_MANY_ROWS_ERROR",
]


@dataclass(frozen=True)
class EvalConfig:
    pred_timeout_s: float = 30.0       # floor of the prediction timeout
    pred_timeout_factor: float = 3.0   # prediction may take this x the gold time
    gold_timeout_s: float = 1800.0    # bird_dev_0701 takes 795 s on a laptop, 300-600 s on Colab
    max_rows: int = 100_000            # predictions returning more rows are wrong
    workers: int = 0                   # 0 = os.cpu_count(); 1 = no subprocesses


# --------------------------------------------------------------------------- execution

def run_query(
    db_file: Union[str, Path], sql: str, timeout_s: float, max_rows: Optional[int] = None
) -> Tuple[Optional[List[tuple]], Optional[str], float]:
    """Run ``sql`` read-only; return ``(rows, None, seconds)`` or ``(None, error, seconds)``.

    Errors: ``"timeout"``, ``"too_many_rows"`` (more than ``max_rows`` rows), or
    ``"<ExceptionClass>: <message>"``. Never raises.
    """
    start = time.monotonic()
    deadline = start + timeout_s
    path = Path(db_file)
    if not path.is_file():
        return None, f"FileNotFoundError: SQLite file not found: {path}", 0.0
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.text_factory = _decode
        conn.set_authorizer(_deny_attach)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_STEPS)
        cur = conn.execute(sql)
        if max_rows is None:
            rows = cur.fetchall()
        else:
            rows = cur.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                return None, TOO_MANY_ROWS_ERROR, time.monotonic() - start
        return [tuple(r) for r in rows], None, time.monotonic() - start
    except Exception as exc:
        elapsed = time.monotonic() - start
        if time.monotonic() > deadline and "interrupt" in str(exc).lower():
            return None, TIMEOUT_ERROR, elapsed
        return None, f"{type(exc).__name__}: {exc}", elapsed
    finally:
        if conn is not None:
            conn.close()


# --------------------------------------------------------------------------- comparison

def _norm(v: Any) -> Any:
    return round(v, FLOAT_DIGITS) if isinstance(v, float) else v


def spider_match(gold_rows: Sequence[tuple], pred_rows: Sequence[tuple], ordered: bool) -> bool:
    """Spider execution match, allowing any column permutation of the prediction."""
    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows:
        return True
    n_cols = len(gold_rows[0])
    if len(pred_rows[0]) != n_cols:
        return False
    gold = [tuple(_norm(v) for v in r) for r in gold_rows]
    pred = [tuple(_norm(v) for v in r) for r in pred_rows]

    def equal(perm: Sequence[int]) -> bool:
        permuted = [tuple(r[j] for j in perm) for r in pred]
        return gold == permuted if ordered else Counter(gold) == Counter(permuted)

    identity = list(range(n_cols))
    if equal(identity):
        return True
    if n_cols == 1:
        return False
    # Candidate prediction columns for each gold column: same multiset of values.
    gold_cols = [Counter(r[i] for r in gold) for i in range(n_cols)]
    pred_cols = [Counter(r[j] for r in pred) for j in range(n_cols)]
    cands = [[j for j in range(n_cols) if pred_cols[j] == gold_cols[i]] for i in range(n_cols)]
    if any(not c for c in cands):
        return False
    order = sorted(range(n_cols), key=lambda i: len(cands[i]))
    perm: List[int] = [-1] * n_cols
    used = [False] * n_cols
    tried = 0

    def search(k: int) -> bool:
        nonlocal tried
        if k == n_cols:
            tried += 1
            return perm != identity and equal(perm)
        i = order[k]
        for j in cands[i]:
            if used[j] or tried >= MAX_PERMUTATIONS:
                continue
            used[j], perm[i] = True, j
            if search(k + 1):
                return True
            used[j] = False
        return False

    return search(0)


def bird_match(gold_rows: Sequence[tuple], pred_rows: Sequence[tuple]) -> bool:
    """Official BIRD rule: ``set(pred) == set(gold)``."""
    return set(pred_rows) == set(gold_rows)


# --------------------------------------------------------------------------- selection

def select_attempt(preds: Iterable[PredictionRow], mode: str) -> Dict[str, PredictionRow]:
    """One prediction per id: ``"first"`` = attempt 0, ``"retry"`` = highest attempt.

    Among rows with the same id and attempt the first in the file wins. With ``"retry"``
    an id with only attempt 0 uses attempt 0.
    """
    if mode not in ("first", "retry"):
        raise ValueError(f"mode must be 'first' or 'retry', got {mode!r}")
    chosen: Dict[str, PredictionRow] = {}
    for p in preds:
        if mode == "first":
            if p.attempt == 0 and p.id not in chosen:
                chosen[p.id] = p
        elif p.id not in chosen or p.attempt > chosen[p.id].attempt:
            chosen[p.id] = p
    return chosen


# --------------------------------------------------------------------------- scoring

@dataclass
class SystemResult:
    """One system's rows on one eval set. ``rows`` carry the per-example detail."""

    system: str
    rows: List[Dict[str, Any]]

    @property
    def scored(self) -> List[Dict[str, Any]]:
        return [r for r in self.rows if r["gold_error"] is None]

    @property
    def n(self) -> int:
        return len(self.rows)

    @property
    def n_scored(self) -> int:
        return len(self.scored)

    @property
    def correct(self) -> int:
        return sum(1 for r in self.scored if r["correct"])

    @property
    def correct_bird(self) -> int:
        return sum(1 for r in self.scored if r["ex_bird"])

    @property
    def accuracy(self) -> float:
        return self.correct / self.n_scored if self.n_scored else 0.0

    @property
    def accuracy_bird(self) -> float:
        return self.correct_bird / self.n_scored if self.n_scored else 0.0

    def by(self, key: str) -> Dict[str, Tuple[int, int]]:
        """``{value: (correct, n_scored)}`` grouped by a row field (e.g. ``"level"``)."""
        out: Dict[str, Tuple[int, int]] = {}
        for r in self.scored:
            k = str(r.get(key))
            c, n = out.get(k, (0, 0))
            out[k] = (c + int(r["correct"]), n + 1)
        return out


def _score_example(task: Tuple[str, str, Dict[str, Optional[str]], EvalConfig, Optional[str]]
                   ) -> Tuple[Optional[str], float, Dict[str, Dict[str, Any]]]:
    """Worker: run gold once, then each system's prediction. Returns gold info + per system."""
    db_file, gold_sql, preds, cfg, db_err = task
    if db_err is not None:
        return f"{DB_MISSING_ERROR}: {db_err}", 0.0, {}
    gold_rows, gold_err, gold_t = run_query(db_file, gold_sql, cfg.gold_timeout_s)
    if gold_err is not None:
        return gold_err, gold_t, {}
    ordered = needs_order(gold_sql)
    timeout = max(cfg.pred_timeout_s, cfg.pred_timeout_factor * gold_t)
    max_rows = max(cfg.max_rows, len(gold_rows))
    out: Dict[str, Dict[str, Any]] = {}
    cache: Dict[str, Dict[str, Any]] = {}  # same SQL from several systems runs once
    for system, sql in preds.items():
        if sql is None:
            out[system] = {"correct": False, "ex_bird": False, "pred_error": MISSING_ERROR, "pred_time_s": 0.0}
            continue
        if not sql.strip():
            out[system] = {"correct": False, "ex_bird": False, "pred_error": EMPTY_ERROR, "pred_time_s": 0.0}
            continue
        if sql not in cache:
            rows, err, t = run_query(db_file, sql, timeout, max_rows)
            if err is None:
                res = {"correct": spider_match(gold_rows, rows, ordered),
                       "ex_bird": bird_match(gold_rows, rows), "pred_error": None}
            else:
                res = {"correct": False, "ex_bird": False, "pred_error": err}
            res["pred_time_s"] = round(t, 4)
            cache[sql] = res
        out[system] = dict(cache[sql])
    return None, gold_t, out


def evaluate(
    examples: Sequence[ExampleRow],
    systems: Dict[str, Dict[str, PredictionRow]],
    config: EvalConfig = EvalConfig(),
    data_root: Optional[str] = None,
    allow_missing_db: bool = False,
    extra: Optional[Dict[str, Dict[str, Any]]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, SystemResult]:
    """Score several systems on one eval set; ``systems`` maps name -> {id: prediction}.

    ``extra`` maps example id -> fields copied into every row (e.g. ``level``).
    Raises ``MissingDatabaseError`` if a database is missing, unless ``allow_missing_db``.
    """
    ids = [ex.id for ex in examples]
    dupes = sorted(i for i, c in Counter(ids).items() if c > 1)
    if dupes:
        raise ValueError(f"duplicate example ids: {', '.join(dupes[:5])}")

    db_files = [str(resolve_db_path(ex.db_path, data_root)) for ex in examples]
    db_errors = {f: check_database(f) for f in dict.fromkeys(db_files)}
    bad = {f: e for f, e in db_errors.items() if e is not None}
    if bad and not allow_missing_db:
        n_rows = sum(1 for f in db_files if f in bad)
        shown = "; ".join(f"{f}: {e}" for f, e in list(bad.items())[:3])
        raise MissingDatabaseError(
            f"{len(bad)} database(s) missing or unreadable ({n_rows} example(s)); "
            f"check --data-root or download them. e.g. {shown}"
        )

    tasks = []
    for ex, db_file in zip(examples, db_files):
        preds = {s: (p[ex.id].pred_sql if ex.id in p else None) for s, p in systems.items()}
        tasks.append((db_file, ex.gold_sql, preds, config, bad.get(db_file)))

    workers = config.workers or os.cpu_count() or 1
    results: List[Tuple[Optional[str], float, Dict[str, Dict[str, Any]]]] = []
    if workers <= 1 or len(tasks) < 2:
        for k, t in enumerate(tasks, 1):
            results.append(_score_example(t))
            if progress:
                progress(k, len(tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for k, r in enumerate(pool.map(_score_example, tasks, chunksize=4), 1):
                results.append(r)
                if progress:
                    progress(k, len(tasks))

    out = {s: SystemResult(s, []) for s in systems}
    for ex, (gold_err, gold_t, per_sys) in zip(examples, results):
        base = {"id": ex.id, "db_id": ex.db_id, **((extra or {}).get(ex.id, {}))}
        for s in systems:
            row = dict(base)
            if gold_err is not None:
                row.update(correct=False, ex_bird=False, pred_error=None, pred_time_s=0.0)
            else:
                row.update(per_sys[s])
            row["gold_error"] = gold_err
            row["gold_time_s"] = round(gold_t, 4)
            out[s].rows.append(row)
    return out
