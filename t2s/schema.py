"""Schema serialization and the single shared prompt template (Track A).

Every dataset goes through ``serialize_schema`` + ``build_prompt`` so that
training (C), inference (D) and evaluation (B) all see the same input format.
Bump ``PROMPT_VERSION`` whenever the output of either function changes.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple, Union

PROMPT_VERSION = "v1"

PROMPT_TEMPLATE = "### SQLite database schema\n{schema_text}\n\n### Question\n{question}\n\n### SQL\n"

MAX_SAMPLE_CHARS = 40

logger = logging.getLogger(__name__)


def _quote_ident(name: str) -> str:
    """Quote an SQLite identifier with double quotes (handles spaces, reserved words, quotes)."""
    return '"' + name.replace('"', '""') + '"'


def _decode(value: bytes) -> str:
    """Decode raw bytes as UTF-8, replacing undecodable bytes."""
    return value.decode("utf-8", errors="replace")


def _connect_ro(db_file: Union[str, Path]) -> sqlite3.Connection:
    """Open an SQLite file read-only (URI mode=ro) with lenient text decoding."""
    path = Path(db_file)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.text_factory = _decode
    return conn


def _format_value(value: object) -> str:
    """Render one sample value: numbers unquoted, text single-quoted and truncated to 40 chars."""
    if isinstance(value, bool):  # not produced by sqlite3, but keep it explicit
        return str(int(value))
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        text = _decode(bytes(value))
    else:
        text = str(value)
    text = " ".join(text.split())  # keep each table on one line
    if len(text) > MAX_SAMPLE_CHARS:
        text = text[:MAX_SAMPLE_CHARS]
    return "'" + text.replace("'", "''") + "'"


def _sample_values(conn: sqlite3.Connection, table: str, column: str, n: int) -> List[str]:
    """Return up to ``n`` distinct non-null values of a column, formatted for the prompt."""
    if n <= 0:
        return []
    sql = "SELECT DISTINCT {c} FROM {t} WHERE {c} IS NOT NULL LIMIT ?".format(
        c=_quote_ident(column), t=_quote_ident(table)
    )
    try:
        rows = conn.execute(sql, (n,)).fetchall()
    except sqlite3.Error:
        return []
    return [_format_value(r[0]) for r in rows]


def _list_tables(conn: sqlite3.Connection) -> List[str]:
    """User tables in sqlite_master order, skipping sqlite_% internal tables."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid"
    ).fetchall()
    return [r[0] for r in rows if not r[0].lower().startswith("sqlite_")]


def _foreign_keys(
    conn: sqlite3.Connection,
    table: str,
    col_names: Dict[str, Dict[str, str]],
    pk_cols: Dict[str, List[str]],
) -> List[Tuple[str, str, str, str]]:
    """(from_table, from_col, to_table, to_col) for each valid FK column pair of ``table``.

    ``col_names`` maps lower-case table name -> {lower-case column name: real column name}
    and ``pk_cols`` maps real table name -> primary-key columns. SQLite identifiers are
    case-insensitive, so FK targets are matched case-insensitively and printed with the
    real (declared) table/column names. FKs whose parent table or column does not exist,
    or whose implicit target cannot be resolved, are skipped with a logged warning.
    """
    tables_ci = {t.lower(): t for t in pk_cols}
    out = []
    rows = conn.execute(f"PRAGMA foreign_key_list({_quote_ident(table)})").fetchall()
    # columns: id, seq, table, from, to, on_update, on_delete, match.
    # SQLite numbers FK constraints in reverse declaration order, so sort by -id.
    for _id, seq, ref_table, from_col, to_col, *_ in sorted(rows, key=lambda r: (-r[0], r[1])):
        real_from = col_names[table.lower()].get(str(from_col).lower())
        real_ref = tables_ci.get(str(ref_table).lower())
        real_to = None
        if real_ref is not None:
            if to_col is None:  # FK references the parent's primary key implicitly
                parent_pk = pk_cols[real_ref]
                real_to = parent_pk[seq] if seq < len(parent_pk) else None
            else:
                real_to = col_names[real_ref.lower()].get(str(to_col).lower())
        if real_from is None or real_ref is None or real_to is None:
            logger.warning(
                "skipping unresolvable foreign key %s.%s -> %s.%s",
                table, from_col, ref_table, to_col if to_col is not None else "<primary key>",
            )
            continue
        out.append((table, real_from, real_ref, real_to))
    return out


def serialize_schema(
    db_file: Union[str, Path], sample_values: bool = False, n_samples: int = 3
) -> str:
    """Serialize an SQLite database schema into the compact text used in prompts.

    One line per table (``table t: col (TYPE, primary key), ...``), then an optional
    ``foreign keys:`` section. With ``sample_values`` each column gets
    ``[examples: ...]`` with up to ``n_samples`` distinct non-null values.
    Output is deterministic for a given file.
    """
    conn = _connect_ro(db_file)
    try:
        tables = _list_tables(conn)
        columns = {}
        pk_cols: Dict[str, List[str]] = {}
        col_names: Dict[str, Dict[str, str]] = {}
        for table in tables:
            info = conn.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
            # columns: cid, name, type, notnull, dflt_value, pk
            info = sorted(info, key=lambda r: r[0])
            columns[table] = info
            pks = sorted((r for r in info if r[5]), key=lambda r: r[5])
            pk_cols[table] = [r[1] for r in pks]
            col_names[table.lower()] = {r[1].lower(): r[1] for r in info}

        lines = []
        for table in tables:
            parts = []
            for _cid, name, col_type, _notnull, _dflt, pk in columns[table]:
                attrs = [a for a in ((col_type or "").strip(), "primary key" if pk else "") if a]
                part = f"{name} ({', '.join(attrs)})" if attrs else name
                if sample_values:
                    values = _sample_values(conn, table, name, n_samples)
                    if values:
                        part += f" [examples: {', '.join(values)}]"
                parts.append(part)
            lines.append(f"table {table}: {', '.join(parts)}")

        fks = []
        for table in tables:
            fks.extend(_foreign_keys(conn, table, col_names, pk_cols))
        if fks:
            lines.append("foreign keys:")
            lines.extend(f"  {ft}.{fc} -> {tt}.{tc}" for ft, fc, tt, tc in fks)
        return "\n".join(lines)
    finally:
        conn.close()


def build_prompt(schema_text: str, question: str) -> str:
    """Return the single shared prompt; the model's SQL completion follows it."""
    return PROMPT_TEMPLATE.format(schema_text=schema_text, question=question)


__all__ = ["PROMPT_VERSION", "PROMPT_TEMPLATE", "serialize_schema", "build_prompt"]
