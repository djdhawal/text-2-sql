"""Tests for t2s.plan (SQL -> linearized query plan) and scripts/build_plans.py."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

sqlglot = pytest.importorskip("sqlglot")
from sqlglot import exp  # noqa: E402

from t2s.formats import ExampleRow, write_examples  # noqa: E402
from t2s.plan import schema_from_sqlite, sql_to_plan, try_sql_to_plan  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from build_plans import failure_reason, plan_path  # noqa: E402

CONCERT_SQL = """
CREATE TABLE stadium (Stadium_ID INT PRIMARY KEY, Location TEXT, Name TEXT, Capacity INT);
CREATE TABLE singer (Singer_ID INT PRIMARY KEY, Name TEXT, Country TEXT, Age INT, Is_male bool);
CREATE TABLE concert (concert_ID INT PRIMARY KEY, concert_Name TEXT, Stadium_ID TEXT, Year TEXT,
    FOREIGN KEY (Stadium_ID) REFERENCES stadium(Stadium_ID));
CREATE TABLE singer_in_concert (concert_ID INT, Singer_ID TEXT, PRIMARY KEY (concert_ID, Singer_ID));
INSERT INTO stadium VALUES (1, 'London', 'Wembley', 90000), (2, 'Glasgow', 'Hampden', 52000),
                           (3, 'Leeds', 'Elland', 37000);
INSERT INTO singer VALUES (1, 'Joe', 'France', 52, 'T'), (2, 'Ann', 'USA', 29, 'F'),
                          (3, 'Bo', 'USA', 41, 'T'), (4, 'Cy', 'France', 25, 'F');
INSERT INTO concert VALUES (1, 'Auditions', '1', '2014'), (2, 'Super', '2', '2015'),
                           (3, 'Home', '1', '2015');
INSERT INTO singer_in_concert VALUES (1, '1'), (1, '2'), (2, '3'), (3, '1');
"""

PETS_SQL = """
CREATE TABLE Student (StuID INTEGER PRIMARY KEY, LName VARCHAR(12), Fname VARCHAR(12), Age INTEGER,
    Sex VARCHAR(1), Major INTEGER);
CREATE TABLE Has_Pet (StuID INTEGER, PetID INTEGER);
CREATE TABLE Pets (PetID INTEGER PRIMARY KEY, PetType VARCHAR(20), pet_age INTEGER, weight REAL);
INSERT INTO Student VALUES (1, 'Smith', 'Linda', 18, 'F', 600), (2, 'Kim', 'Tracy', 19, 'F', 600),
                           (3, 'Jones', 'Shiela', 21, 'M', 520);
INSERT INTO Has_Pet VALUES (1, 1), (1, 2), (2, 3);
INSERT INTO Pets VALUES (1, 'cat', 3, 12.0), (2, 'dog', 2, 13.4), (3, 'dog', 1, 9.3);
"""

EMPLOYEE_SQL = """
CREATE TABLE employee (emp_id INTEGER PRIMARY KEY, name TEXT, manager_id INTEGER, salary REAL,
    dept, "hire date" TEXT, "order" INTEGER);
INSERT INTO employee VALUES (1, 'Ada', NULL, 100, 'eng', '2001-01-01', 1),
                            (2, 'Bob', 1, 120, 'eng', '2005-01-01', 2),
                            (3, 'Cid', 1, 80, 'ops', '2010-06-01', 3);
"""

DB_SCRIPTS = {"concert": CONCERT_SQL, "pets": PETS_SQL, "employee": EMPLOYEE_SQL}

# Realistic Spider-style gold queries (db, sql), covering the common constructs.
CORPUS: List[Tuple[str, str]] = [
    ("concert", "SELECT count(*) FROM singer"),
    ("concert", "SELECT name ,  country ,  age FROM singer ORDER BY age DESC"),
    ("concert", "SELECT avg(age) ,  min(age) ,  max(age) FROM singer WHERE country  =  'France'"),
    ("concert", "SELECT DISTINCT country FROM singer WHERE age  >  20"),
    ("concert", "SELECT country ,  count(*) FROM singer GROUP BY country"),
    ("concert", "SELECT name FROM singer WHERE age  >  (SELECT avg(age) FROM singer)"),
    ("concert", "SELECT location ,  name FROM stadium WHERE capacity BETWEEN 5000 AND 60000"),
    ("concert", "SELECT T2.name ,  count(*) FROM concert AS T1 JOIN stadium AS T2 "
                "ON T1.stadium_id  =  T2.stadium_id GROUP BY T1.stadium_id"),
    ("concert", "SELECT T2.name ,  T2.capacity FROM concert AS T1 JOIN stadium AS T2 "
                "ON T1.stadium_id  =  T2.stadium_id WHERE T1.year  >=  2014 "
                "GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1"),
    ("concert", "SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)"),
    ("concert", "SELECT country FROM singer WHERE age  >  40 INTERSECT "
                "SELECT country FROM singer WHERE age  <  30"),
    ("concert", "SELECT name FROM stadium EXCEPT SELECT T2.name FROM concert AS T1 JOIN stadium AS T2 "
                "ON T1.stadium_id  =  T2.stadium_id WHERE T1.year  =  2014"),
    ("concert", "SELECT T2.name FROM singer_in_concert AS T1 JOIN singer AS T2 "
                "ON T1.singer_id  =  T2.singer_id JOIN concert AS T3 "
                "ON T1.concert_id  =  T3.concert_id WHERE T3.year  =  2014"),
    ("concert", "SELECT name FROM singer WHERE country  =  \"France\" AND name LIKE '%o%'"),
    ("concert", "SELECT year FROM concert GROUP BY year ORDER BY count(*) DESC LIMIT 1"),
    ("concert", "select count(*) from concert where stadium_id = "
                "(select stadium_id from stadium order by capacity desc limit 1)"),
    ("concert", "SELECT name FROM stadium WHERE capacity > 50000 UNION "
                "SELECT name FROM stadium WHERE location = 'Leeds'"),
    ("concert", "SELECT T1.name FROM stadium AS T1 LEFT JOIN concert AS T2 "
                "ON T1.stadium_id = T2.stadium_id WHERE T2.concert_id IS NULL"),
    ("pets", "SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid "
             "JOIN pets AS T3 ON T2.petid  =  T3.petid WHERE T1.sex  =  'F' AND T3.pettype  =  'dog'"),
    ("pets", "SELECT T1.fname ,  T1.sex FROM student AS T1 JOIN has_pet AS T2 "
             "ON T1.stuid  =  T2.stuid GROUP BY T1.stuid HAVING count(*)  >  1"),
    ("pets", "SELECT major ,  age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 "
             "JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid "
             "WHERE T3.pettype  =  'cat')"),
    ("pets", "SELECT stuid FROM student EXCEPT SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 "
             "ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid "
             "WHERE T3.pettype  =  'cat'"),
    ("pets", "SELECT pettype ,  avg(pet_age) ,  max(pet_age) FROM pets GROUP BY pettype"),
    ("pets", "SELECT petid ,  weight FROM pets WHERE pet_age  >  1 ORDER BY weight LIMIT 2"),
    ("pets", "SELECT fname FROM student WHERE stuid IN (SELECT stuid FROM has_pet) "
             "AND lname LIKE 'S%'"),
    ("pets", "SELECT count(DISTINCT pettype) FROM pets"),
    ("pets", "SELECT T1.fname FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid "
             "JOIN pets AS T3 ON T3.petid = T2.petid WHERE T3.pettype = 'cat' INTERSECT "
             "SELECT T1.fname FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid "
             "JOIN pets AS T3 ON T3.petid = T2.petid WHERE T3.pettype = 'dog'"),
    ("employee", "SELECT e1.name ,  e2.name FROM employee AS e1 JOIN employee AS e2 "
                 "ON e1.manager_id  =  e2.emp_id WHERE e1.salary  >  e2.salary"),
    ("employee", "SELECT name FROM employee AS e WHERE salary  >  "
                 "(SELECT avg(salary) FROM employee WHERE dept  =  e.dept)"),
    ("employee", "SELECT name FROM employee AS e WHERE NOT EXISTS "
                 "(SELECT 1 FROM employee AS m WHERE m.manager_id = e.emp_id)"),
    ("employee", "SELECT dept ,  sum(salary) FROM employee GROUP BY dept "
                 "HAVING sum(salary)  >  100 ORDER BY sum(salary) DESC"),
    ("employee", "SELECT `hire date` ,  \"order\" FROM employee WHERE salary NOT BETWEEN 90 AND 110"),
    ("employee", "SELECT t.dept FROM (SELECT dept ,  count(*) AS n FROM employee GROUP BY dept) AS t "
                 "WHERE t.n  >  1"),
]


def _make_db(path: Path, script: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()
    return path


@pytest.fixture()
def dbs(tmp_path: Path) -> Dict[str, Path]:
    return {name: _make_db(tmp_path / "db" / name / f"{name}.sqlite", script)
            for name, script in DB_SCRIPTS.items()}


@pytest.fixture()
def schemas(dbs: Dict[str, Path]) -> Dict[str, dict]:
    return {name: schema_from_sqlite(path) for name, path in dbs.items()}


def _plan(schemas: Dict[str, dict], db: str, sql: str) -> str:
    plan, error = try_sql_to_plan(sql, schemas[db])
    assert plan is not None, error
    return plan


# ---------------------------------------------------------------- schema_from_sqlite


def test_schema_from_sqlite_declared_names_and_types(schemas: Dict[str, dict]) -> None:
    assert schemas["pets"] == {
        "Student": {"StuID": "INTEGER", "LName": "VARCHAR(12)", "Fname": "VARCHAR(12)",
                    "Age": "INTEGER", "Sex": "VARCHAR(1)", "Major": "INTEGER"},
        "Has_Pet": {"StuID": "INTEGER", "PetID": "INTEGER"},
        "Pets": {"PetID": "INTEGER", "PetType": "VARCHAR(20)", "pet_age": "INTEGER", "weight": "REAL"},
    }
    # an untyped column becomes TEXT; names with spaces/keywords are kept as declared
    assert schemas["employee"]["employee"]["dept"] == "TEXT"
    assert "hire date" in schemas["employee"]["employee"]


def test_schema_from_sqlite_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        schema_from_sqlite(tmp_path / "nope.sqlite")


# ---------------------------------------------------------------- exact plans


def test_scan_filter_aggregate(schemas: Dict[str, dict]) -> None:
    sql = "SELECT avg(age) ,  min(age) FROM singer WHERE country  =  'France'"
    assert _plan(schemas, "concert", sql) == (
        "#1 SCAN singer WHERE singer.Country = 'France'\n"
        "#2 AGGREGATE #1 -> AVG(singer.Age), MIN(singer.Age)\n"
        "#3 PROJECT #2 -> AVG(singer.Age), MIN(singer.Age)"
    )


def test_join_group_sort_limit_drops_aliases_and_pushes_filters(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "concert", CORPUS[8][1]) == (
        "#1 SCAN concert WHERE concert.Year >= 2014\n"
        "#2 SCAN stadium\n"
        "#3 JOIN #1 #2 ON concert.Stadium_ID = stadium.Stadium_ID\n"
        "#4 AGGREGATE #3 GROUP BY stadium.Stadium_ID -> COUNT(*)\n"
        "#5 SORT #4 BY COUNT(*) DESC LIMIT 1\n"
        "#6 PROJECT #5 -> stadium.Name, stadium.Capacity"
    )


def test_order_by_output_name_uses_column(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "concert", CORPUS[1][1]) == (
        "#1 SCAN singer\n"
        "#2 SORT #1 BY singer.Age DESC\n"
        "#3 PROJECT #2 -> singer.Name, singer.Country, singer.Age"
    )


def test_not_in_subquery_is_planned_first(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "concert", CORPUS[9][1]) == (
        "#1 SCAN concert\n"
        "#2 PROJECT #1 -> concert.Stadium_ID\n"
        "#3 SCAN stadium WHERE stadium.Stadium_ID NOT IN #2\n"
        "#4 PROJECT #3 -> stadium.Name"
    )


def test_except_keeps_left_and_right(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "concert", CORPUS[11][1]) == (
        "#1 SCAN stadium\n"
        "#2 PROJECT #1 -> stadium.Name\n"
        "#3 SCAN concert WHERE concert.Year = 2014\n"
        "#4 SCAN stadium\n"
        "#5 JOIN #3 #4 ON concert.Stadium_ID = stadium.Stadium_ID\n"
        "#6 PROJECT #5 -> stadium.Name\n"
        "#7 EXCEPT #2 #6"
    )


def test_having_and_distinct(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "pets", CORPUS[19][1]) == (
        "#1 SCAN Student\n"
        "#2 SCAN Has_Pet\n"
        "#3 JOIN #1 #2 ON Student.StuID = Has_Pet.StuID\n"
        "#4 AGGREGATE #3 GROUP BY Student.StuID -> COUNT(*) HAVING COUNT(*) > 1\n"
        "#5 PROJECT #4 -> Student.Fname, Student.Sex"
    )
    assert _plan(schemas, "concert", CORPUS[3][1]) == (
        "#1 SCAN singer WHERE singer.Age > 20\n"
        "#2 PROJECT DISTINCT #1 -> singer.Country"
    )


def test_self_join_keeps_aliases_and_cross_table_filter(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "employee", CORPUS[27][1]) == (
        "#1 SCAN employee AS e1\n"
        "#2 SCAN employee AS e2\n"
        "#3 JOIN #1 #2 ON e1.manager_id = e2.emp_id\n"
        "#4 FILTER #3 WHERE e1.salary > e2.salary\n"
        "#5 PROJECT #4 -> e1.name, e2.name"
    )


def test_correlated_subquery_keeps_outer_alias(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "employee", CORPUS[28][1]) == (
        "#1 SCAN employee WHERE employee.dept = e.dept\n"
        "#2 AGGREGATE #1 -> AVG(employee.salary)\n"
        "#3 PROJECT #2 -> AVG(employee.salary)\n"
        "#4 SCAN employee AS e WHERE e.salary > #3\n"
        "#5 PROJECT #4 -> e.name"
    )


def test_left_join_filter_not_pushed_to_null_side(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "concert", CORPUS[17][1]) == (
        "#1 SCAN stadium\n"
        "#2 SCAN concert\n"
        "#3 LEFT JOIN #1 #2 ON stadium.Stadium_ID = concert.Stadium_ID\n"
        "#4 FILTER #3 WHERE concert.concert_ID IS NULL\n"
        "#5 PROJECT #4 -> stadium.Name"
    )


def test_double_quoted_string_and_quoted_identifiers(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "concert", CORPUS[13][1]).splitlines()[0] == (
        "#1 SCAN singer WHERE singer.Country = 'France' AND singer.Name LIKE '%o%'"
    )
    assert _plan(schemas, "employee", CORPUS[31][1]) == (
        "#1 SCAN employee WHERE employee.salary NOT BETWEEN 90 AND 110\n"
        '#2 PROJECT #1 -> employee."hire date", employee."order"'
    )


def test_derived_table_and_cte(schemas: Dict[str, dict]) -> None:
    assert _plan(schemas, "employee", CORPUS[32][1]) == (
        "#1 SCAN employee\n"
        "#2 AGGREGATE #1 GROUP BY employee.dept -> COUNT(*)\n"
        "#3 PROJECT #2 -> employee.dept, COUNT(*) AS n\n"
        "#4 SCAN #3 AS t WHERE t.n > 1\n"
        "#5 PROJECT #4 -> t.dept"
    )
    sql = ("WITH big AS (SELECT stadium_id FROM stadium WHERE capacity > 50000) "
           "SELECT count(*) FROM big")
    assert _plan(schemas, "concert", sql) == (
        "#1 SCAN stadium WHERE stadium.Capacity > 50000\n"
        "#2 PROJECT #1 -> stadium.Stadium_ID\n"
        "#3 SCAN #2 AS big\n"
        "#4 AGGREGATE #3 -> COUNT(*)\n"
        "#5 PROJECT #4 -> COUNT(*)"
    )


def test_union_all_with_order_and_limit(schemas: Dict[str, dict]) -> None:
    sql = "SELECT name FROM singer UNION ALL SELECT name FROM stadium ORDER BY name LIMIT 5"
    plan = _plan(schemas, "concert", sql).splitlines()
    assert plan[-2:] == ["#5 UNION ALL #2 #4", "#6 SORT #5 BY name LIMIT 5"]


def test_star_unnamed_derived_table_and_backticks(schemas: Dict[str, dict]) -> None:
    sql = "SELECT T1.* FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.concert_id"
    assert _plan(schemas, "concert", sql).splitlines()[-1] == "#4 PROJECT #3 -> singer.*"
    sql = "SELECT count(*) FROM (SELECT * FROM singer WHERE age > 30 GROUP BY country)"
    assert _plan(schemas, "concert", sql) == (
        "#1 SCAN singer WHERE singer.Age > 30\n"
        "#2 AGGREGATE #1 GROUP BY singer.Country\n"
        "#3 PROJECT #2 -> *\n"
        "#4 SCAN #3\n"
        "#5 AGGREGATE #4 -> COUNT(*)\n"
        "#6 PROJECT #5 -> COUNT(*)"
    )
    sql = "SELECT T1.`hire date` FROM employee AS T1 WHERE T1.`order` > 1 ORDER BY 1 LIMIT 2, 1"
    assert _plan(schemas, "employee", sql) == (
        '#1 SCAN employee WHERE employee."order" > 1\n'
        '#2 SORT #1 BY employee."hire date" LIMIT 1 OFFSET 2\n'
        '#3 PROJECT #2 -> employee."hire date"'
    )


def test_scalar_subquery_in_select_and_not_null(schemas: Dict[str, dict]) -> None:
    sql = ("SELECT name, (SELECT count(*) FROM concert AS c WHERE c.stadium_id = s.stadium_id) AS n "
           "FROM stadium AS s WHERE capacity IS NOT NULL")
    assert _plan(schemas, "concert", sql) == (
        "#1 SCAN stadium WHERE stadium.Capacity IS NOT NULL\n"
        "#2 SCAN concert WHERE concert.Stadium_ID = stadium.Stadium_ID\n"
        "#3 AGGREGATE #2 -> COUNT(*)\n"
        "#4 PROJECT #3 -> COUNT(*)\n"
        "#5 PROJECT #1 -> stadium.Name, #4 AS n"
    )


# ---------------------------------------------------------------- failures, determinism


@pytest.mark.parametrize("sql", [
    "SELECT nam FROM singer",            # unknown column
    "SELECT name FROM singers",          # unknown table
    "SELECT FROM WHERE",                 # not SQL
    "INSERT INTO singer VALUES (1)",     # not a query
    "",
])
def test_unplannable_returns_none(schemas: Dict[str, dict], sql: str) -> None:
    assert sql_to_plan(sql, schemas["concert"]) is None
    plan, error = try_sql_to_plan(sql, schemas["concert"])
    assert plan is None and error and ":" in error


def test_plan_missing_a_table_is_rejected(schemas: Dict[str, dict], monkeypatch: pytest.MonkeyPatch) -> None:
    """A builder that loses FROM (e.g. a sqlglot with other AST keys) must fail, not emit a plan."""
    import t2s.plan as plan_mod

    real_arg = plan_mod._arg
    monkeypatch.setattr(plan_mod, "_arg", lambda node, name: None if name == "from_" else real_arg(node, name))
    sql = "SELECT name FROM singer WHERE age > 30"
    plan, error = try_sql_to_plan(sql, schemas["concert"])
    assert plan is None and error is not None and "PlanError" in error
    monkeypatch.undo()
    assert "SCAN singer" in (sql_to_plan(sql, schemas["concert"]) or "")


def test_arg_reads_old_sqlglot_keys() -> None:
    from t2s.plan import _arg

    select = sqlglot.parse_one("SELECT 1 FROM t", read="sqlite")
    from_ = _arg(select, "from_")
    assert isinstance(from_, exp.From)
    select.args["from"] = select.args.pop("from_", None) or select.args.pop("from")  # pre-30 layout
    assert _arg(select, "from_") is from_


def test_deterministic(schemas: Dict[str, dict]) -> None:
    for db, sql in CORPUS:
        assert sql_to_plan(sql, schemas[db]) == sql_to_plan(sql, schemas[db])


# ---------------------------------------------------------------- faithfulness on the corpus


def _tables_read(sql: str, schema: dict) -> set:
    tree = sqlglot.parse_one(sql, read="sqlite")
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    real = {t.lower(): t for t in schema}
    return {real[t.name.lower()] for t in tree.find_all(exp.Table)
            if t.name.lower() not in ctes and t.name.lower() in real}


def test_corpus_runs_on_fixture_dbs(dbs: Dict[str, Path]) -> None:
    for db, sql in CORPUS:
        conn = sqlite3.connect(dbs[db])
        try:
            conn.execute(sql).fetchall()
        finally:
            conn.close()


def test_corpus_plans_are_faithful_dags(schemas: Dict[str, dict]) -> None:
    assert len(CORPUS) >= 30
    for db, sql in CORPUS:
        plan = _plan(schemas, db, sql)
        lines = plan.splitlines()
        # numbered #1..#n, each step only uses earlier steps, every step but the last is used
        used = set()
        for k, line in enumerate(lines, start=1):
            assert line.startswith(f"#{k} "), (sql, line)
            refs = {int(r) for r in re.findall(r"#(\d+)", line[len(f"#{k} "):])}
            assert all(r < k for r in refs), (sql, line)
            used |= refs
        assert used == set(range(1, len(lines))), (sql, plan)
        # every table the SQL reads is scanned by name
        scanned = set(re.findall(r'SCAN ("[^"]+"|\w+)', plan))
        for table in _tables_read(sql, schemas[db]):
            assert table in scanned or f'"{table}"' in scanned, (sql, table, plan)


# ---------------------------------------------------------------- build_plans CLI


def test_failure_reason_masks_names() -> None:
    a = failure_reason("OptimizeError: Column 'nam' could not be resolved. Line: 1, Col: 10")
    b = failure_reason("OptimizeError: Column 'xyz' could not be resolved. Line: 3, Col: 2")
    assert a == b == "OptimizeError: Column '_' could not be resolved"
    assert failure_reason("FileNotFoundError: SQLite file not found: data/x/y.sqlite") == (
        "FileNotFoundError: SQLite file not found: <db file>")


def test_plan_path() -> None:
    assert plan_path("data/examples/spider_dev.jsonl") == Path("data/examples/spider_dev.plan.jsonl")
    assert plan_path("x/y.txt", ".p.jsonl") == Path("x/y.txt.p.jsonl")


def test_build_plans_cli(tmp_path: Path, dbs: Dict[str, Path]) -> None:
    root = tmp_path / "db"
    rows = [
        ExampleRow(id="spider_dev_0000", db_id="concert", db_path="concert/concert.sqlite",
                   question="q", schema_text="s", gold_sql="SELECT count(*) FROM singer",
                   source="spider"),
        ExampleRow(id="spider_dev_0001", db_id="concert", db_path="concert/concert.sqlite",
                   question="q", schema_text="s", gold_sql="SELECT nam FROM singer",
                   source="spider"),
        ExampleRow(id="spider_dev_0002", db_id="gone", db_path="gone/gone.sqlite",
                   question="q", schema_text="s", gold_sql="SELECT 1", source="spider"),
        ExampleRow(id="spider_dev_0003", db_id="pets", db_path="pets/pets.sqlite",
                   question="q", schema_text="s", gold_sql=CORPUS[18][1], source="spider"),
    ]
    examples = tmp_path / "ex" / "spider_dev.jsonl"
    write_examples(rows, examples)
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_plans.py"), "--examples", str(examples),
         "--data-root", str(root)],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert "planned 2/4 (50.0%)" in proc.stdout
    assert "OptimizeError: Column '_' could not be" in proc.stdout
    assert "FileNotFoundError" in proc.stdout
    out = [json.loads(line) for line in (tmp_path / "ex" / "spider_dev.plan.jsonl").open()]
    assert [r["id"] for r in out] == ["spider_dev_0000", "spider_dev_0003"]
    assert list(out[0]) == ["id", "plan"]
    assert out[0]["plan"] == "#1 SCAN singer\n#2 AGGREGATE #1 -> COUNT(*)\n#3 PROJECT #2 -> COUNT(*)"
