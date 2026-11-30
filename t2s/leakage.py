"""Train-vs-eval leakage check (Track A).

The project plan's rule: no evaluation database may appear in training, and no
training question may be a near-duplicate of an evaluation question.

* Database overlap: a train db and an eval db with the same ``db_id`` (compared
  case-insensitively, as SQLite names are), the same schema, or a similar
  schema. The schema fingerprint is the SHA-1 of the row's ``schema_text`` with
  every ``[examples: ...]`` part removed, so plain and ``_sv`` files compare
  equal. "Similar schema" catches one source database reused under a new name
  with extra or missing tables: the dbs share at least ``SIMILAR_MIN_SHARED``
  casefolded (table, column) pairs, and those cover at least
  ``SIMILAR_CONTAINMENT`` of the smaller db's pairs.
* Near-duplicate question: normalized questions (lowercase, punctuation to
  spaces, collapsed whitespace) are equal, or their token sets have Jaccard
  similarity >= ``near_dup_threshold``. BIRD questions carry a ``"\\nHint: ..."``
  suffix (docs/formats.md); only the part before it is compared.

Candidate pairs come from a prefix-filtered inverted index (Bayardo et al.,
"Scaling up all pairs similarity search", WWW 2007), so ~18k train x ~5k eval
questions never needs a full O(n*m) scan.

Spider-Syn, Spider-Realistic and Spider-DK reuse Spider dev databases by
design; that is eval-vs-eval and is never checked here. Spider's own train and
dev databases are disjoint (Yu et al. 2018, https://arxiv.org/abs/1809.08887),
as are BIRD's (Li et al. 2023, https://arxiv.org/abs/2305.03111), but the two
benchmarks are NOT disjoint from each other. Known cases, all found by this check:

* Spider train ``formula_1`` ~ BIRD dev ``formula_1`` (same db_id, Ergast F1 data);
* Spider train ``soccer_1`` ~ BIRD dev ``european_football_2`` (similar schema:
  both are the Kaggle European Soccer database; BIRD adds a ``Match`` table);
* BIRD train ``world`` ~ Spider dev ``world_1`` (similar schema: the MySQL
  ``world`` sample database).

So ``db_overlap`` is expected to be non-empty on the full data. ``leaky_train_ids``
gives the train rows to drop; scripts/build_all.py drops them (and near-duplicate
train questions) from the train files by default.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from t2s.formats import ExampleRow, resolve_db_path

HINT_MARKER = "\nHint:"

# One sample value as written by t2s.schema._format_value: a single-quoted string
# with '' escapes, or a bare number (int/float repr has no quote, comma or bracket).
_VALUE = r"(?:'(?:[^']|'')*'|[^',\]\s]+)"
_EXAMPLES_RE = re.compile(r" \[examples: " + _VALUE + r"(?:, " + _VALUE + r")*\]")
_PUNCT_RE = re.compile(r"[^\w\s]")

_EPS = 1e-9

SIMILAR_MIN_SHARED = 8
SIMILAR_CONTAINMENT = 0.8
# ", " that is not inside "(...)", i.e. between two columns of one table line.
_COL_SPLIT_RE = re.compile(r", (?![^()]*\))")


def _column_name(col: str) -> str:
    """Drop the trailing ``" (type[, primary key])"`` group from one serialized column.

    The group is matched by balancing parentheses from the end, so nested types such as
    ``char(35)`` or ``float(10,2)`` (Spider ``world_1``) and names that contain parentheses
    such as ``Enrollment (K-12)`` (BIRD) are both handled.
    """
    if not col.endswith(")"):
        return col
    depth = 0
    for i in range(len(col) - 1, -1, -1):
        if col[i] == ")":
            depth += 1
        elif col[i] == "(":
            depth -= 1
            if depth == 0:
                return col[:i - 1] if i > 0 and col[i - 1] == " " else col
    return col


@dataclass
class LeakageReport:
    """Result of ``check_leakage``.

    ``db_overlap``: ``(train_db_id, eval_db_id, reason)``, reason ``"same db_id"``,
    ``"same schema"`` or ``"similar schema"``. ``near_dups``: ``(train_id, eval_id, score)``, score 1.0
    for an exact normalized match, else the token-set Jaccard similarity.
    ``exact_dups``: number of those pairs whose normalized questions are equal.
    """

    db_overlap: List[Tuple[str, str, str]] = field(default_factory=list)
    near_dups: List[Tuple[str, str, float]] = field(default_factory=list)
    exact_dups: int = 0

    @property
    def near_dup_train_ids(self) -> Set[str]:
        """Ids of train rows involved in at least one near-duplicate pair."""
        return {t for t, _e, _s in self.near_dups}


def strip_sample_values(schema_text: str) -> str:
    """Remove every ``[examples: ...]`` part, giving the plain serialize_schema text."""
    return _EXAMPLES_RE.sub("", schema_text)


def schema_fingerprint(schema_text: str) -> str:
    """SHA-1 hex digest of the schema text without sample values."""
    return hashlib.sha1(strip_sample_values(schema_text).encode("utf-8")).hexdigest()


def schema_columns(schema_text: str) -> Set[Tuple[str, str]]:
    """Casefolded ``(table, column)`` pairs read from serialize_schema text (types ignored)."""
    pairs: Set[Tuple[str, str]] = set()
    for line in strip_sample_values(schema_text).splitlines():
        if not line.startswith("table ") or ": " not in line:
            continue
        table, cols = line[len("table "):].split(": ", 1)
        for col in _COL_SPLIT_RE.split(cols):
            pairs.add((table.casefold(), _column_name(col).casefold()))
    return pairs


def similar_schema(a: Set[Tuple[str, str]], b: Set[Tuple[str, str]]) -> bool:
    """True if two column-pair sets share enough pairs to be the same source database."""
    shared = len(a & b)
    return shared >= SIMILAR_MIN_SHARED and shared >= SIMILAR_CONTAINMENT * min(len(a), len(b)) - _EPS


def question_core(question: str) -> str:
    """The question without a BIRD ``"\\nHint: ..."`` suffix."""
    return question.split(HINT_MARKER, 1)[0]


def normalize_question(question: str) -> str:
    """Lowercase, punctuation to spaces, whitespace collapsed (Hint suffix dropped)."""
    return " ".join(_PUNCT_RE.sub(" ", question_core(question).lower()).split())


def _dedupe(rows: Iterable[ExampleRow]) -> List[ExampleRow]:
    """Keep the first row per id (plain and _sv files of one split share ids)."""
    seen: Set[str] = set()
    out: List[ExampleRow] = []
    for r in rows:
        if r.id not in seen:
            seen.add(r.id)
            out.append(r)
    return out


def _db_overlap(
    train: Sequence[ExampleRow], eval_: Sequence[ExampleRow], data_root: Optional[str]
) -> List[Tuple[str, str, str]]:
    """Pairs of (train db, eval db) that share a db_id, a schema, a similar schema or (with data_root) a file."""

    def distinct(rows: Sequence[ExampleRow]) -> Dict[Tuple[str, str], ExampleRow]:
        out: Dict[Tuple[str, str], ExampleRow] = {}
        for r in rows:
            out.setdefault((r.db_id, r.db_path), r)
        return out

    def file_key(r: ExampleRow) -> str:
        return os.path.realpath(resolve_db_path(r.db_path, data_root)) if data_root else ""

    by_id: Dict[str, Set[str]] = defaultdict(set)
    by_fp: Dict[str, Set[str]] = defaultdict(set)
    by_file: Dict[str, Set[str]] = defaultdict(set)
    for r in distinct(eval_).values():
        by_id[r.db_id.casefold()].add(r.db_id)
        by_fp[schema_fingerprint(r.schema_text)].add(r.db_id)
        if data_root:
            by_file[file_key(r)].add(r.db_id)
    eval_cols = [(r.db_id, schema_columns(r.schema_text)) for r in distinct(eval_).values()]

    found: Dict[Tuple[str, str], str] = {}
    for r in distinct(train).values():
        for e in by_id.get(r.db_id.casefold(), ()):
            found[(r.db_id, e)] = "same db_id"
        same_schema = set(by_fp.get(schema_fingerprint(r.schema_text), ()))
        if data_root:
            same_schema |= by_file.get(file_key(r), set())
        for e in same_schema:
            found.setdefault((r.db_id, e), "same schema")
        cols = schema_columns(r.schema_text)
        for e, e_cols in eval_cols:
            if (r.db_id, e) not in found and similar_schema(cols, e_cols):
                found[(r.db_id, e)] = "similar schema"
    return sorted((t, e, why) for (t, e), why in found.items())


def _near_dups(
    train: Sequence[ExampleRow], eval_: Sequence[ExampleRow], threshold: float
) -> Tuple[List[Tuple[str, str, float]], int]:
    """Prefix-filtered all-pairs Jaccard join between train and eval questions."""
    t_norm = [normalize_question(r.question) for r in train]
    e_norm = [normalize_question(r.question) for r in eval_]
    t_sets = [set(n.split()) for n in t_norm]
    e_sets = [set(n.split()) for n in e_norm]

    # Global token order: rarest first, so prefixes hold the most selective tokens.
    df: Counter = Counter()
    for s in t_sets + e_sets:
        df.update(s)

    def prefix(tokens: Set[str]) -> List[str]:
        ordered = sorted(tokens, key=lambda tok: (df[tok], tok))
        # If J(x, y) >= t then |x & y| >= ceil(t * |x|), so x and y must share a
        # token within the first |x| - ceil(t * |x|) + 1 tokens of each.
        need = max(1, math.ceil(threshold * len(ordered) - _EPS))
        return ordered[: len(ordered) - need + 1]

    index: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(t_sets):
        for tok in prefix(s):
            index[tok].append(i)

    pairs: List[Tuple[str, str, float]] = []
    exact = 0
    for j, es in enumerate(e_sets):
        if not es:
            continue
        cands = {i for tok in prefix(es) for i in index.get(tok, ())}
        for i in cands:
            ts = t_sets[i]
            if min(len(ts), len(es)) < threshold * max(len(ts), len(es)) - _EPS:
                continue  # length filter: Jaccard <= min/max
            jac = len(ts & es) / len(ts | es)
            if t_norm[i] == e_norm[j]:
                exact += 1
                pairs.append((train[i].id, eval_[j].id, 1.0))
            elif jac >= threshold - _EPS:
                pairs.append((train[i].id, eval_[j].id, round(jac, 4)))
    pairs.sort(key=lambda p: (-p[2], p[1], p[0]))
    return pairs, exact


def check_leakage(
    train_rows: Iterable[ExampleRow],
    eval_rows: Iterable[ExampleRow],
    data_root: Optional[str] = None,
    near_dup_threshold: float = 0.9,
) -> LeakageReport:
    """Check train rows against eval rows for shared databases and near-duplicate questions.

    Rows are de-duplicated by id first. With ``data_root``, train and eval dbs whose
    ``db_path`` resolves to the same file also count as ``"same schema"``.
    """
    if not 0.0 < near_dup_threshold <= 1.0:
        raise ValueError(f"near_dup_threshold must be in (0, 1], got {near_dup_threshold}")
    train = _dedupe(train_rows)
    eval_ = _dedupe(eval_rows)
    root = str(data_root) if data_root is not None else None
    pairs, exact = _near_dups(train, eval_, near_dup_threshold)
    return LeakageReport(db_overlap=_db_overlap(train, eval_, root), near_dups=pairs, exact_dups=exact)


def leaky_train_ids(report: LeakageReport, train_rows: Iterable[ExampleRow]) -> Set[str]:
    """Ids of train rows to drop: rows on a db in ``report.db_overlap`` plus near-duplicate rows."""
    bad_dbs = {t for t, _e, _why in report.db_overlap}
    return {r.id for r in train_rows if r.db_id in bad_dbs} | report.near_dup_train_ids


def format_summary(
    report: LeakageReport,
    train_rows: Sequence[ExampleRow],
    eval_rows: Sequence[ExampleRow],
    max_list: int = 20,
) -> str:
    """Human-readable summary table plus up to ``max_list`` offenders of each kind."""
    train, eval_ = _dedupe(train_rows), _dedupe(eval_rows)
    stats = [
        ("train rows", len(train)),
        ("eval rows", len(eval_)),
        ("train dbs", len({r.db_id for r in train})),
        ("eval dbs", len({r.db_id for r in eval_})),
        ("db overlaps", len(report.db_overlap)),
        ("near-dup pairs", len(report.near_dups)),
        ("  of which exact", report.exact_dups),
        ("train rows flagged", len(report.near_dup_train_ids)),
        ("eval rows hit", len({e for _t, e, _s in report.near_dups})),
    ]
    width = max(len(k) for k, _ in stats)
    lines = ["leakage check", "-" * (width + 10)]
    lines += [f"{k:<{width}}  {v:>8}" for k, v in stats]
    if report.db_overlap:
        lines.append(f"DB OVERLAP (first {min(max_list, len(report.db_overlap))}):")
        lines += [f"  train {t} ~ eval {e} ({why})" for t, e, why in report.db_overlap[:max_list]]
    if report.near_dups:
        q = {r.id: question_core(r.question) for r in list(train) + list(eval_)}
        lines.append(f"near-duplicate questions (first {min(max_list, len(report.near_dups))}):")
        for t, e, s in report.near_dups[:max_list]:
            lines.append(f"  {s:.2f}  {t}: {q.get(t, '')!r}")
            lines.append(f"        {e}: {q.get(e, '')!r}")
    return "\n".join(lines)


__all__ = [
    "LeakageReport",
    "check_leakage",
    "format_summary",
    "leaky_train_ids",
    "normalize_question",
    "question_core",
    "schema_columns",
    "schema_fingerprint",
    "similar_schema",
    "strip_sample_values",
]
