"""Tests for the 18-class error taxonomy and for schema linking."""
import pytest

from src.error_taxonomy import ERROR_CLASSES, classify_error
from src.schema_linking import link_schema, linking_recall, score_tables, tables_in_sql, words


def crashed(message):
    return {"ok": False, "rows": [], "error": message}


def ran(rows):
    return {"ok": True, "rows": rows, "error": None}


GOLD = [("Delhi", 1500)]


def test_exactly_18_classes():
    assert len(ERROR_CLASSES) == 18


@pytest.mark.parametrize("sql, result, gold, expected", [
    ("", crashed("x"), GOLD, "empty_generation"),
    ("SELECT x", crashed("OperationalError: no such column: x"), GOLD, "no_such_column"),
    ("SELECT * FROM t", crashed("OperationalError: no such table: t"), GOLD, "no_such_table"),
    ("SELECT id", crashed("OperationalError: ambiguous column name: id"), GOLD, "ambiguous_column"),
    ("SELEC", crashed('OperationalError: near "SELEC": syntax error'), GOLD, "syntax_error"),
    ("SELECT YEAR(d)", crashed("OperationalError: no such function: YEAR"), GOLD, "no_such_function"),
    ("SELECT 1", crashed("OperationalError: misuse of aggregate: SUM()"), GOLD, "misuse_of_aggregate"),
    ("SELECT 1", crashed("OperationalError: timeout after 30s"), GOLD, "timeout"),
    ("SELECT 1", crashed("DatabaseError: disk image is malformed"), GOLD, "other_execution_error"),
    ("SELECT 1", ran([]), GOLD, "empty_result"),
    ("SELECT 1", ran([(None, None)]), GOLD, "null_result"),
    ("SELECT 1", ran([("Delhi", 1500), ("Mumbai", 1200)]), GOLD, "too_many_rows"),
    ("SELECT 1", ran([("Delhi", 1)]), [("Delhi", 1), ("Pune", 2)], "too_few_rows"),
    ("SELECT 1", ran([("Delhi",)]), GOLD, "wrong_column_count"),
    ("SELECT 1", ran([(1500, "Delhi")]), GOLD, "column_order_only"),
    ("SELECT 1", ran([(0.33333,)]), [(0.3333,)], "rounding_or_type_only"),
    ("SELECT 1", ran([(7,)]), [(5,)], "wrong_aggregate_value"),
    ("SELECT 1", ran([("Mumbai", 1200)]), GOLD, "wrong_values_same_shape"),
    ("SELECT 1", ran([("Delhi", 1500)]), GOLD, "correct"),
])
def test_classify_error(sql, result, gold, expected):
    assert classify_error(sql, result, gold) == expected


# ---------------- schema linking
def test_words_splits_camel_and_snake():
    assert {"signup", "date", "customer"} <= words("SignupDate of customer_id")


def test_score_prefers_relevant_tables(toy_db):
    scores = score_tables(toy_db, "Which city's customers spent the most?", "spent = SUM(amount)")
    assert scores["customers"] > scores["products"] and scores["orders"] > scores["products"]


def test_small_db_keeps_all_tables(toy_db):
    assert len(link_schema(toy_db, "anything")) == 4


def test_filtering_drops_products(toy_db):
    chosen = link_schema(toy_db, "Which city's customers spent the most?", "spent = SUM(amount)",
                         keep_all_if_at_most=0, max_tables=2)
    assert "products" not in chosen and {"customers", "orders"} <= set(chosen)


def test_tables_in_sql():
    sql = "SELECT c.city FROM customers c JOIN orders o ON c.customer_id = o.customer_id"
    assert tables_in_sql(sql, ["customers", "orders", "products"]) == ["customers", "orders"]


@pytest.mark.parametrize("chosen, gold, expected", [
    (["a", "b"], ["a", "b"], 1.0), (["a"], ["a", "b"], 0.5)])
def test_linking_recall(chosen, gold, expected):
    assert linking_recall(chosen, gold) == expected


def test_hybrid_linking_uses_meaning_not_just_words(toy_db):
    import numpy as np
    def fake_embedder(texts):                       # 'money' only matches orders through MEANING (amount)
        vectors = [[1.0, 0.0] if ("amount" in t or "money" in t) else [0.0, 1.0] for t in texts]
        return np.asarray(vectors)
    chosen = link_schema(toy_db, "How much money came in?", "", keep_all_if_at_most=0, max_tables=1,
                         mode="hybrid", embedder=fake_embedder)
    assert chosen[0] == "orders"
