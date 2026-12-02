"""Spider difficulty levels (easy / medium / hard / extra) from a gold SQL query.

A port of ``eval_hardness`` from the official Spider evaluation script
(``evaluation.py`` in taoyds/spider and taoyds/test-suite-sql-eval), using sqlglot instead
of Spider's own parser. It reproduces the official counting rules, quirks included, so
the breakdown is comparable with published Spider numbers:

* component1: WHERE, GROUP BY, ORDER BY, LIMIT (one each if present), one per extra table
  in FROM (joins), one per OR and one per LIKE in the ON / WHERE / HAVING conditions;
* component2: nested queries, i.e. subqueries used as condition values in ON / WHERE /
  HAVING, plus one for a top-level INTERSECT / UNION / EXCEPT (subqueries in FROM do not
  count);
* others: one each for more than one aggregate, more than one SELECT column, more than
  one WHERE condition and more than one GROUP BY column.

Official quirks kept on purpose: in WHERE and HAVING the "aggregate" count actually counts
negated conditions (``NOT IN``, ``NOT LIKE``, ...), and in HAVING also each AND/OR; HAVING
aggregates themselves do not count. Only the outermost (leftmost, for set operations)
SELECT is counted; ORDER BY / LIMIT on a set operation belong to its right-hand side in
Spider's parser and are not counted either.

Only meaningful for Spider-style SQL (Spider dev, Spider-Syn, Spider-Realistic, Spider-DK).
BIRD has its own difficulty labels in the meta files.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

LEVELS: Tuple[str, ...] = ("easy", "medium", "hard", "extra")
UNKNOWN = "unknown"


def _unparen(node):
    from sqlglot import exp

    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _leftmost_select(node):
    """The SELECT whose components Spider counts, and whether a set operation follows it."""
    from sqlglot import exp

    node = _unparen(node)
    set_op = False
    while True:
        if isinstance(node, exp.Subquery):
            node = node.this
        elif isinstance(node, exp.SetOperation):
            set_op = True
            node = node.this
        elif isinstance(node, exp.Paren):
            node = node.this
        else:
            break
    return node, set_op


def _flatten(cond) -> Tuple[List, List[str]]:
    """Condition tree -> (leaf conditions, connectors); like Spider's [cond, 'and', cond, ...]."""
    from sqlglot import exp

    cond = _unparen(cond)
    if isinstance(cond, (exp.And, exp.Or)):
        left_leaves, left_ops = _flatten(cond.this)
        right_leaves, right_ops = _flatten(cond.expression)
        op = "or" if isinstance(cond, exp.Or) else "and"
        return left_leaves + right_leaves, left_ops + [op] + right_ops
    return [cond], []


def _is_negated(leaf) -> bool:
    """Spider's ``not_op``: NOT IN / NOT LIKE / NOT BETWEEN / NOT EXISTS (not IS NOT)."""
    from sqlglot import exp

    return isinstance(leaf, exp.Not) and not isinstance(_unparen(leaf.this), exp.Is)


def _is_like(leaf) -> bool:
    from sqlglot import exp

    inner = _unparen(leaf.this) if isinstance(leaf, exp.Not) else leaf
    return isinstance(inner, (exp.Like, exp.ILike))


def _count_subqueries(leaf) -> int:
    """Subqueries directly inside a condition (not ones nested inside those).

    A set operation inside the subquery (``IN (SELECT a ... UNION SELECT b ...)``) is one.
    """
    from sqlglot import exp

    query_types = (exp.Select, exp.SetOperation)
    count = 0
    for sel in leaf.find_all(*query_types):
        parent = sel.parent
        nested = False
        while parent is not None and parent is not leaf:
            if isinstance(parent, query_types):
                nested = True
                break
            parent = parent.parent
        if not nested:
            count += 1
    return count


def _is_agg(node) -> bool:
    from sqlglot import exp

    node = _unparen(node)
    if isinstance(node, exp.Alias):
        node = _unparen(node.this)
    return isinstance(node, exp.AggFunc)


def _order_agg_count(node) -> int:
    """Spider's ORDER BY val_unit: (op, col_unit1, col_unit2); count aggregated col_units."""
    from sqlglot import exp

    node = _unparen(node)
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        return int(_is_agg(node.this)) + int(_is_agg(node.expression))
    return int(_is_agg(node))


def components(sql: str) -> Tuple[int, int, int]:
    """``(component1, component2, others)`` counts of a query; raises if it cannot parse."""
    import sqlglot
    from sqlglot import exp

    tree = sqlglot.parse_one(sql, read="sqlite")
    sel, set_op = _leftmost_select(tree)
    if not isinstance(sel, exp.Select):
        raise ValueError(f"not a SELECT query: {type(sel).__name__}")

    from_ = sel.args.get("from_") or sel.args.get("from")
    joins = sel.args.get("joins") or []
    n_tables = (1 if from_ is not None else 0) + len(joins)

    on_leaves: List = []
    on_ops: List[str] = []
    for j in joins:
        on = j.args.get("on")
        if on is not None:
            leaves, ops = _flatten(on)
            on_leaves += leaves
            on_ops += ops
    where = sel.args.get("where")
    where_leaves, where_ops = _flatten(where.this) if where is not None else ([], [])
    having = sel.args.get("having")
    having_leaves, having_ops = _flatten(having.this) if having is not None else ([], [])
    group = sel.args.get("group")
    group_items = list(group.expressions) if group is not None else []
    order = sel.args.get("order")
    order_items = list(order.expressions) if order is not None else []
    limit = sel.args.get("limit")

    # component1
    comp1 = 0
    comp1 += 1 if where_leaves else 0
    comp1 += 1 if group_items else 0
    comp1 += 1 if order_items else 0
    comp1 += 1 if limit is not None else 0
    comp1 += max(n_tables - 1, 0)
    all_ops = on_ops + where_ops + having_ops
    all_leaves = on_leaves + where_leaves + having_leaves
    comp1 += sum(1 for op in all_ops if op == "or")
    comp1 += sum(1 for leaf in all_leaves if _is_like(leaf))

    # component2
    comp2 = sum(min(_count_subqueries(leaf), 2) for leaf in all_leaves)
    comp2 += 1 if set_op else 0

    # others
    select_items = list(sel.expressions)
    agg = sum(1 for e in select_items if _is_agg(e))
    agg += sum(1 for leaf in where_leaves if _is_negated(leaf))
    agg += sum(1 for e in group_items if _is_agg(e))
    agg += sum(_order_agg_count(o.this if isinstance(o, exp.Ordered) else o) for o in order_items)
    agg += sum(1 for leaf in having_leaves if _is_negated(leaf)) + len(having_ops)
    others = 0
    others += 1 if agg > 1 else 0
    others += 1 if len(select_items) > 1 else 0
    others += 1 if len(where_leaves) > 1 else 0
    others += 1 if len(group_items) > 1 else 0
    return comp1, comp2, others


def hardness(sql: str) -> str:
    """Spider difficulty of ``sql``: easy, medium, hard, extra, or ``unknown`` if unparsable."""
    try:
        c1, c2, oth = components(sql)
    except Exception:
        return UNKNOWN
    if c1 <= 1 and oth == 0 and c2 == 0:
        return "easy"
    if (oth <= 2 and c1 <= 1 and c2 == 0) or (c1 <= 2 and oth < 2 and c2 == 0):
        return "medium"
    if ((oth > 2 and c1 <= 2 and c2 == 0)
            or (2 < c1 <= 3 and oth <= 2 and c2 == 0)
            or (c1 <= 1 and oth == 0 and c2 <= 1)):
        return "hard"
    return "extra"


def hardness_or_none(sql: Optional[str]) -> Optional[str]:
    return None if sql is None else hardness(sql)
