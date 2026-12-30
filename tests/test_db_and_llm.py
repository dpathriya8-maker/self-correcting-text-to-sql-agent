"""Tests for src/db.py (safe execution, schema text) and src/llm.py (SQL extraction)."""
import pytest

from src.db import execute_sql, list_tables, schema_text, table_columns
from src.llm import FakeLLM, extract_sql


# ---------------- execute_sql
def test_simple_select(toy_db):
    result = execute_sql(toy_db, "SELECT COUNT(*) FROM customers")
    assert result["ok"] and result["rows"] == [(5,)] and result["columns"] == ["COUNT(*)"]


def test_example_answer(toy_db):
    sql = ("SELECT c.city, SUM(o.amount) AS spent FROM customers c JOIN orders o "
           "ON c.customer_id = o.customer_id WHERE o.order_date LIKE '2026%' "
           "GROUP BY c.city ORDER BY spent DESC LIMIT 1")
    assert execute_sql(toy_db, sql)["rows"] == [("Delhi", 1500.0)]


def test_bad_column_returns_error_not_crash(toy_db):
    result = execute_sql(toy_db, "SELECT total_amount FROM orders")
    assert not result["ok"] and "no such column" in result["error"]


def test_read_only_blocks_writes(toy_db):
    result = execute_sql(toy_db, "DELETE FROM orders")
    assert not result["ok"] and "readonly" in result["error"].replace(" ", "").lower()


def test_two_statements_refused(toy_db):
    assert not execute_sql(toy_db, "SELECT 1; SELECT 2")["ok"]


def test_timeout(toy_db):
    slow = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
            "SELECT COUNT(*) FROM n")
    result = execute_sql(toy_db, slow, timeout_seconds=0.3)
    assert not result["ok"] and "timeout" in result["error"]


def test_max_rows_cap(toy_db):
    result = execute_sql(toy_db, "SELECT * FROM order_items", max_rows=3)
    assert len(result["rows"]) == 3


def test_list_tables(toy_db):
    assert set(list_tables(toy_db)) == {"customers", "orders", "products", "order_items"}


def test_table_columns(toy_db):
    assert [name for name, _ in table_columns(toy_db, "orders")] == \
        ["order_id", "customer_id", "order_date", "amount"]


def test_schema_text_has_foreign_key_and_examples(toy_db):
    text = schema_text(toy_db, ["orders"])
    assert "FK customer_id -> customers.customer_id" in text and "e.g." in text


def test_null_amount_ignored_by_sum(toy_db):
    rows = execute_sql(toy_db, "SELECT SUM(amount), COUNT(amount), COUNT(*) FROM orders "
                               "WHERE customer_id = 2")["rows"]
    assert rows == [(1200.0, 1, 2)]                       # NULL skipped by SUM and COUNT(col)


# ---------------- extract_sql
@pytest.mark.parametrize("reply, expected", [
    ("```sql\nSELECT 1;\n```", "SELECT 1"),
    ("```SQL\nselect a from t\n```", "select a from t"),
    ("Answer: SELECT a FROM t; -- done", "SELECT a FROM t"),
    ("Here you go\nWITH x AS (SELECT 1) SELECT * FROM x;", "WITH x AS (SELECT 1) SELECT * FROM x"),
    ("I cannot answer that.", ""),
    ("first ```sql\nSELECT 1\n``` final ```sql\nSELECT 2\n```", "SELECT 2"),
])
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected


def test_fake_llm_routes_and_repeats_last():
    llm = FakeLLM([("PLAN TASK", ["p1", "p2"])], default="d")
    assert [llm.generate("PLAN TASK x"), llm.generate("PLAN TASK y"), llm.generate("PLAN TASK z"),
            llm.generate("other")] == ["p1", "p2", "p2", "d"]
    assert llm.calls == 4
