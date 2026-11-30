"""Turn a gold SQL query into a linearized query plan (a DAG of relational steps).

The plan is an *exploratory* training target: the model first writes the plan, then
the SQL (see ``t2s.generation``, format ``plan-v1``). One step per line, numbered
``#1..#n`` in dependency order, so every step only refers to earlier steps::

    #1 SCAN singer WHERE singer.Country = 'France'
    #2 AGGREGATE #1 -> AVG(singer.Age), MIN(singer.Age)
    #3 PROJECT #2 -> AVG(singer.Age), MIN(singer.Age)

Step types (``<expr>`` is SQLite syntax, ``#k`` is the output of step k)::

    SCAN <table>[ AS <alias>][ WHERE <expr>]      read a table (single-table filters pushed down)
    SCAN #k AS <alias>[ WHERE <expr>]             read a derived table / CTE under a name
    [LEFT |RIGHT |FULL ]JOIN #a #b[ ON <expr> | USING (<cols>)]
    FILTER #k WHERE <expr>                        filters that span several tables
    AGGREGATE #k[ GROUP BY <exprs>][ -> <aggregates>][ HAVING <expr>]
    SORT #k BY <keys>[ LIMIT n][ OFFSET m]
    PROJECT[ DISTINCT] #k -> <exprs>[ LIMIT n][ OFFSET m]
    UNION|UNION ALL|INTERSECT|EXCEPT #a #b
    LIMIT #k n[ OFFSET m]                         a LIMIT on a set operation without ORDER BY

A subquery inside an expression is planned first and referenced by its step,
e.g. ``SCAN stadium WHERE stadium.Stadium_ID NOT IN #1`` or ``singer.Age > #2``.

sqlglot does the hard part: parsing, and resolving every column to its table with
``sqlglot.optimizer.qualify`` against the real schema (so unknown tables or columns fail).
The steps mirror ``sqlglot.planner`` (Scan, Join, Aggregate, Sort, SetOperation), but are
built here from the qualified AST: ``sqlglot.planner.Plan`` keeps dependencies in unordered
sets (the two sides of ``a EXCEPT b`` cannot be told apart when both scan the same table),
leaves WHERE subqueries unplanned, and rewrites expressions with internal names
(``_a_0``, ``_g0``, ``_o_0``); the full optimizer also rewrites subqueries into joins on
``_u_0`` CTEs, so its plan would no longer resemble the SQL the model has to write.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import sqlglot
from sqlglot import exp
from sqlglot.dialects.sqlite import SQLite
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from t2s.schema import _connect_ro, _list_tables, _quote_ident

Schema = Dict[str, Dict[str, str]]

_SAFE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# SQLite keywords (sqlite.org/lang_keywords.html); identifiers spelled like one get quoted.
_SQLITE_KEYWORDS = frozenset("""
ABORT ACTION ADD AFTER ALL ALTER ALWAYS ANALYZE AND AS ASC ATTACH AUTOINCREMENT BEFORE BEGIN
BETWEEN BY CASCADE CASE CAST CHECK COLLATE COLUMN COMMIT CONFLICT CONSTRAINT CREATE CROSS
CURRENT CURRENT_DATE CURRENT_TIME CURRENT_TIMESTAMP DATABASE DEFAULT DEFERRABLE DEFERRED
DELETE DESC DETACH DISTINCT DO DROP EACH ELSE END ESCAPE EXCEPT EXCLUDE EXCLUSIVE EXISTS
EXPLAIN FAIL FILTER FIRST FOLLOWING FOR FOREIGN FROM FULL GENERATED GLOB GROUP GROUPS HAVING
IF IGNORE IMMEDIATE IN INDEX INDEXED INITIALLY INNER INSERT INSTEAD INTERSECT INTO IS ISNULL
JOIN KEY LAST LEFT LIKE LIMIT MATCH MATERIALIZED NATURAL NO NOT NOTHING NOTNULL NULL NULLS OF
OFFSET ON OR ORDER OTHERS OUTER OVER PARTITION PLAN PRAGMA PRECEDING PRIMARY QUERY RAISE RANGE
RECURSIVE REFERENCES REGEXP REINDEX RELEASE RENAME REPLACE RESTRICT RETURNING RIGHT ROLLBACK
ROW ROWS SAVEPOINT SELECT SET TABLE TEMP TEMPORARY THEN TIES TO TRANSACTION TRIGGER UNBOUNDED
UNION UNIQUE UPDATE USING VACUUM VALUES VIEW VIRTUAL WHEN WHERE WINDOW WITH WITHOUT
""".split())


class PlanError(ValueError):
    """The query uses a construct this planner does not cover."""


def schema_from_sqlite(db_file: Union[str, Path]) -> Schema:
    """Return ``{table: {column: declared type}}`` for an SQLite file (opened read-only).

    Names are as declared; an empty declared type becomes ``"TEXT"`` so sqlglot accepts it.
    """
    conn = _connect_ro(db_file)
    try:
        out: Schema = {}
        for table in _list_tables(conn):
            info = conn.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
            out[table] = {r[1]: ((r[2] or "").strip() or "TEXT") for r in sorted(info)}
        return out
    except sqlite3.Error as exc:
        raise ValueError(f"cannot read schema of {db_file}: {exc}") from exc
    finally:
        conn.close()


def sql_to_plan(sql: str, schema: Schema) -> Optional[str]:
    """Linearized plan text for ``sql``, or None if it cannot be parsed, qualified or planned."""
    return try_sql_to_plan(sql, schema)[0]


def try_sql_to_plan(sql: str, schema: Schema) -> Tuple[Optional[str], Optional[str]]:
    """Like ``sql_to_plan`` but returns ``(plan, None)`` or ``(None, "ErrorClass: message")``."""
    try:
        return _plan(sql, schema), None
    except Exception as exc:  # sqlglot raises many error types; never let one escape
        msg = " ".join(str(exc).split())
        return None, f"{type(exc).__name__}: {msg}"


# --------------------------------------------------------------------------- internals


class _Generator(SQLite.Generator):
    """SQLite generator that writes ``x NOT IN ...`` instead of ``NOT x IN ...``."""

    def not_sql(self, expression: exp.Not) -> str:
        inner = expression.this
        if isinstance(inner, (exp.In, exp.Like, exp.Glob, exp.Between, exp.Is)):
            this_sql = self.sql(inner, "this")
            rest = self.sql(inner)[len(this_sql):]
            if isinstance(inner, exp.Is) and rest.startswith(" IS "):
                return f"{this_sql} IS NOT{rest[len(' IS'):]}"
            if not isinstance(inner, exp.Is) and rest.startswith(" "):
                return f"{this_sql} NOT{rest}"
        return super().not_sql(expression)


def _needs_quote(name: str) -> bool:
    return not _SAFE_IDENT.fullmatch(name) or name.upper() in _SQLITE_KEYWORDS


def _ident(name: str) -> exp.Identifier:
    return exp.Identifier(this=name, quoted=_needs_quote(name))


def _plan(sql: str, schema: Schema) -> str:
    """Parse, qualify and plan ``sql``; raises on any failure."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Query):
        raise PlanError(f"not a query: {type(tree).__name__}")
    tables_ci = {t.lower(): t for t in schema}
    columns_ci = {t.lower(): {c.lower(): c for c in cols} for t, cols in schema.items()}
    user_aliases = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    user_aliases |= {s.alias.lower() for s in tree.find_all(exp.Subquery) if s.alias}
    _double_quoted_strings(tree, columns_ci, user_aliases)
    tree = qualify(
        tree, schema=schema, dialect="sqlite", expand_stars=False,
        quote_identifiers=False, validate_qualify_columns=True,
    )
    _restore_names(tree, tables_ci, columns_ci, user_aliases)
    builder = _Builder()
    builder.query(tree, {})
    _check_tables_scanned(tree, builder.scanned)
    return "\n".join(builder.steps)


def _arg(node: exp.Expr, name: str) -> Optional[exp.Expr]:
    """``node.args[name]``, also under the pre-30 key without the trailing ``_`` (``from``/``with``)."""
    value = node.args.get(name)
    if value is None and name.endswith("_"):
        value = node.args.get(name[:-1])
    return value


def _check_tables_scanned(tree: exp.Expr, scanned: Set[str]) -> None:
    """Raise PlanError unless every base table the query reads has a SCAN step."""
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    read = {t.name.lower() for t in tree.find_all(exp.Table) if t.name.lower() not in ctes}
    missing = sorted(read - scanned)
    if missing:
        raise PlanError(f"plan does not scan table(s) {', '.join(missing)}")


def _double_quoted_strings(
    tree: exp.Expr, columns_ci: Dict[str, Dict[str, str]], user_aliases: Set[str]
) -> None:
    """SQLite reads an unknown ``"word"`` as a string literal (Spider relies on it): do the same."""
    known = {c for cols in columns_ci.values() for c in cols} | user_aliases
    for col in list(tree.find_all(exp.Column)):
        ident = col.this
        if (
            not col.table and isinstance(ident, exp.Identifier) and ident.quoted
            and ident.name.lower() not in known
        ):
            col.replace(exp.Literal.string(ident.name))


def _restore_names(
    tree: exp.Expr,
    tables_ci: Dict[str, str],
    columns_ci: Dict[str, Dict[str, str]],
    user_aliases: Set[str],
) -> None:
    """Declared table/column names, table names instead of aliases where unambiguous, no auto aliases.

    Per SELECT scope, an alias is replaced by its table name when that table is read only
    once in the scope, the name does not clash with another alias there, and no correlated
    subquery that uses the alias reads a table of that name itself.
    """
    scopes = list(traverse_scope(tree))  # leaf scopes first
    columns = [list(s.columns) for s in scopes]
    sources = [dict(s.selected_sources) for s in scopes]
    for scope, cols, selected in zip(scopes, columns, sources):
        base = {
            alias.lower(): src for alias, (_node, src) in selected.items()
            if isinstance(src, exp.Table) and src.name.lower() in tables_ci
        }
        counts = Counter(src.name.lower() for src in base.values())
        names = {a.lower() for a in selected}
        rename = {
            alias: tables_ci[src.name.lower()] for alias, src in base.items()
            if alias == src.name.lower()
            or (counts[src.name.lower()] == 1 and src.name.lower() not in names)
        }
        for col in cols:  # correlated uses: the inner query must not read a same-named table
            alias = col.table.lower()
            inner = col.find_ancestor(exp.Select)
            if alias in rename and inner is not None and inner is not scope.expression:
                inner_names = {n.lower() for t in inner.find_all(exp.Table)
                               for n in (t.name, t.alias_or_name)}
                if rename[alias].lower() in inner_names and alias != rename[alias].lower():
                    del rename[alias]
        stars = [p for p in scope.expression.expressions if isinstance(p, exp.Column)
                 and p.is_star] if isinstance(scope.expression, exp.Select) else []
        for col in cols + stars:
            src = base.get(col.table.lower())
            if src is None:
                continue
            real = columns_ci[src.name.lower()].get(col.name.lower())
            if real and not col.is_star:
                col.set("this", _ident(real))
            table = rename.get(col.table.lower())
            if table:
                col.set("table", _ident(table))
        for alias, src in base.items():
            src.set("this", _ident(tables_ci[src.name.lower()]))
            src.set("alias", None if alias in rename else exp.TableAlias(this=_ident(alias)))
        # A lone derived table that qualify had to name (``_0``) stays unnamed.
        if len(selected) == 1:
            ((alias, (node, _src)),) = selected.items()
            node = node.parent if isinstance(node.parent, exp.Subquery) else node
            if isinstance(node, exp.Subquery) and alias.lower() not in user_aliases:
                node.set("alias", None)
                for col in cols + stars:
                    if col.table.lower() == alias.lower():
                        col.set("table", None)

    # Drop the output aliases qualify added (keep the ones the SQL wrote); ORDER BY
    # references to a dropped alias get the projected expression instead.
    for select in tree.find_all(exp.Select):
        dropped = {}
        for proj in select.expressions:
            if isinstance(proj, exp.Alias) and proj.alias.lower() not in user_aliases:
                dropped[proj.alias.lower()] = proj.this
                proj.replace(proj.this)
        order = select.args.get("order")
        if order is not None and dropped:
            for key in order.expressions:
                for col in _outer_nodes(key, exp.Column):
                    if not col.table and col.name.lower() in dropped:
                        col.replace(dropped[col.name.lower()].copy())

    for ident in tree.find_all(exp.Identifier):
        ident.set("quoted", _needs_quote(ident.name))


def _outer_nodes(expr: exp.Expr, kind: type) -> List[exp.Expr]:
    """Nodes of ``kind`` in ``expr`` outside nested queries and window functions (DFS order)."""
    out = []
    for node in expr.walk(bfs=False, prune=lambda n: n is not expr and isinstance(
            n, (exp.Query, exp.Subquery, exp.Window))):
        if isinstance(node, kind) and not node.find_ancestor(exp.Window):
            out.append(node)
    return out


class _Builder:
    """Emits plan steps in dependency order; each method returns the ``#k`` of its result."""

    def __init__(self) -> None:
        self.steps: List[str] = []
        self.gen = _Generator(dialect="sqlite")
        self.scanned: Set[str] = set()  # lower-cased base tables with a SCAN step

    def add(self, text: str) -> str:
        ref = f"#{len(self.steps) + 1}"
        self.steps.append(f"{ref} {text}")
        return ref

    def render(self, expr: exp.Expr, ctes: Dict[str, str]) -> str:
        """SQL text of an expression; nested queries are planned and replaced by ``#k``."""
        expr = expr.copy()
        nested = [
            n for n in expr.walk(bfs=False, prune=lambda n: n is not expr and isinstance(n, exp.Query))
            if isinstance(n, exp.Query) and n is not expr
        ]
        for query in nested:
            target = query.parent if isinstance(query.parent, exp.Subquery) else query
            ref = exp.Var(this=self.query(query, ctes))
            if target is expr:
                return ref.name
            target.replace(ref)
        return self.gen.generate(expr)

    def query(self, node: exp.Expr, ctes: Dict[str, str]) -> str:
        """Plan a SELECT, set operation or parenthesized query."""
        with_ = _arg(node, "with_")
        if with_ is not None:
            ctes = dict(ctes)
            for cte in with_.expressions:
                ctes[cte.alias.lower()] = self.query(cte.this, ctes)
        if isinstance(node, exp.Subquery):
            ref = self.query(node.this, ctes)
            return self._sort_or_limit(ref, node, ctes)
        if isinstance(node, exp.SetOperation):
            left = self.query(node.left, ctes)
            right = self.query(node.right, ctes)
            op = type(node).__name__.upper()
            if not node.args.get("distinct"):
                op += " ALL"
            if op in ("INTERSECT ALL", "EXCEPT ALL"):
                raise PlanError(f"unsupported set operation {op}")
            return self._sort_or_limit(self.add(f"{op} {left} {right}"), node, ctes)
        if isinstance(node, exp.Select):
            return self.select(node, ctes)
        raise PlanError(f"unsupported query node {type(node).__name__}")

    def _limit_text(self, node: exp.Expr) -> str:
        text = ""
        limit = node.args.get("limit")
        if limit is not None:
            text += f" LIMIT {self.gen.generate(limit.expression)}"
        offset = node.args.get("offset")
        if offset is not None:
            text += f" OFFSET {self.gen.generate(offset.expression)}"
        return text

    def _sort_or_limit(self, ref: str, node: exp.Expr, ctes: Dict[str, str]) -> str:
        order = node.args.get("order")
        if order is not None:
            keys = ", ".join(self.render(o, ctes) for o in order.expressions)
            return self.add(f"SORT {ref} BY {keys}{self._limit_text(node)}")
        limit_text = self._limit_text(node)
        return self.add(f"LIMIT {ref}{limit_text[len(' LIMIT'):]}") if limit_text else ref

    def _source(self, source: exp.Expr, pushed: List[exp.Expr], ctes: Dict[str, str]) -> str:
        """A SCAN step for one FROM/JOIN source, with its pushed-down filters."""
        if isinstance(source, exp.Table) and source.name.lower() in ctes and not source.db:
            text = f"SCAN {ctes[source.name.lower()]} AS {self.gen.generate(_ident(source.alias_or_name))}"
        elif isinstance(source, exp.Table):
            text = f"SCAN {self.gen.generate(source)}"
            self.scanned.add(source.name.lower())
        elif isinstance(source, exp.Subquery) and isinstance(source.this, exp.Query):
            text = f"SCAN {self.query(source.this, ctes)}"
            if source.alias:
                text += f" AS {self.gen.generate(_ident(source.alias))}"
        else:
            raise PlanError(f"unsupported FROM source {type(source).__name__}")
        if pushed:
            text += " WHERE " + self.render(exp.and_(*pushed, copy=False) if len(pushed) > 1
                                            else pushed[0], ctes)
        return self.add(text)

    def select(self, node: exp.Select, ctes: Dict[str, str]) -> str:
        from_ = _arg(node, "from_")
        joins = node.args.get("joins") or []
        where = node.args.get("where")
        if from_ is None:
            if joins or where is not None:
                raise PlanError("JOIN or WHERE without FROM")
            projections = ", ".join(self.render(e, ctes) for e in node.expressions)
            return self.add(f"PROJECT -> {projections}")

        sources = [from_.this] + [j.this for j in joins]
        names = [s.alias_or_name.lower() for s in sources]
        pushed: Dict[str, List[exp.Expr]] = {n: [] for n in names}
        rest: List[exp.Expr] = []
        if where is not None and not joins:
            pushed[names[0]].append(where.this)
        elif where is not None:
            nullable = self._null_supplying(names, joins)
            for conj in where.this.flatten() if isinstance(where.this, exp.And) else [where.this]:
                used = {c.table.lower() for c in _outer_nodes(conj, exp.Column) if c.table}
                (only,) = used if len(used) == 1 else (None,)
                if only in pushed and only not in nullable:
                    pushed[only].append(conj)
                else:
                    rest.append(conj)

        refs = [self._source(s, pushed[n], ctes) for s, n in zip(sources, names)]
        cur = refs[0]
        for join, right in zip(joins, refs[1:]):
            side = f"{join.side} " if join.side else ""
            text = f"{side}JOIN {cur} {right}"
            if join.args.get("on") is not None:
                text += f" ON {self.render(join.args['on'], ctes)}"
            elif join.args.get("using"):
                cols = ", ".join(self.gen.generate(u) for u in join.args["using"])
                text += f" USING ({cols})"
            cur = self.add(text)
        if rest:
            cond = exp.and_(*rest, copy=False) if len(rest) > 1 else rest[0]
            cur = self.add(f"FILTER {cur} WHERE {self.render(cond, ctes)}")

        cur = self._aggregate(node, cur, ctes)
        distinct = node.args.get("distinct") is not None
        order = node.args.get("order")
        limit_text = self._limit_text(node)
        if order is not None:
            keys = ", ".join(self.render(o, ctes) for o in order.expressions)
            # DISTINCT happens before LIMIT, so then the LIMIT goes on the PROJECT step.
            cur = self.add(f"SORT {cur} BY {keys}{'' if distinct else limit_text}")
            if not distinct:
                limit_text = ""
        projections = ", ".join(self.render(e, ctes) for e in node.expressions)
        return self.add(f"PROJECT{' DISTINCT' if distinct else ''} {cur} -> {projections}{limit_text}")

    @staticmethod
    def _null_supplying(names: Sequence[str], joins: Sequence[exp.Join]) -> Set[str]:
        """Sources whose rows an outer join may pad with NULLs (WHERE must not be pushed there)."""
        out: Set[str] = set()
        for i, join in enumerate(joins, start=1):
            side = (join.side or "").upper()
            if side in ("LEFT", "FULL"):
                out.add(names[i])
            if side in ("RIGHT", "FULL"):
                out.update(names[:i])
        return out

    def _aggregate(self, node: exp.Select, cur: str, ctes: Dict[str, str]) -> str:
        group = node.args.get("group")
        having = node.args.get("having")
        scope_exprs = list(node.expressions)
        if having is not None:
            scope_exprs.append(having.this)
        if node.args.get("order") is not None:
            scope_exprs.extend(node.args["order"].expressions)
        aggs: List[str] = []
        for e in scope_exprs:
            for agg in _outer_nodes(e, exp.AggFunc):
                text = self.render(agg, ctes)
                if text not in aggs:
                    aggs.append(text)
        if group is None and not aggs and having is None:
            return cur
        text = f"AGGREGATE {cur}"
        if group is not None:
            text += " GROUP BY " + ", ".join(self.render(g, ctes) for g in group.expressions)
        if aggs:
            text += " -> " + ", ".join(aggs)
        if having is not None:
            text += f" HAVING {self.render(having.this, ctes)}"
        return self.add(text)


__all__ = ["PlanError", "schema_from_sqlite", "sql_to_plan", "try_sql_to_plan"]
