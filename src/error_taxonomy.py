"""18-class error taxonomy: WHY a prediction failed, not just THAT it failed.

Group A - the SQL crashed (9 classes), Group B - it ran but the rows are wrong (9 classes).
"""
from .metrics import _normalise_value, results_match

ERROR_CLASSES = {
    # ---- A. execution errors (the SQL did not run)
    "empty_generation":      "A: the model gave no SQL at all",
    "no_such_column":        "A: invented / misspelled column (schema hallucination)",
    "no_such_table":         "A: invented / misspelled table",
    "ambiguous_column":      "A: column exists in 2 joined tables, no alias given",
    "syntax_error":          "A: SQL grammar broken (missing comma, bad quote)",
    "no_such_function":      "A: used a non-SQLite function, e.g. YEAR(), DATEDIFF()",
    "misuse_of_aggregate":   "A: aggregate in WHERE, nested aggregates",
    "timeout":               "A: ran too long (missing join condition -> huge cross join)",
    "other_execution_error": "A: any other crash",
    # ---- B. ran, but wrong result
    "empty_result":          "B: returned 0 rows (over-filtering, wrong value spelling)",
    "null_result":           "B: returned only NULLs (wrong column / join)",
    "too_many_rows":         "B: more rows than gold (missing filter / LIMIT / DISTINCT)",
    "too_few_rows":          "B: fewer rows than gold (extra filter, inner vs left join)",
    "wrong_column_count":    "B: selected extra or missing columns",
    "column_order_only":     "B: same values, different column order (likely FALSE NEGATIVE)",
    "rounding_or_type_only": "B: same values after rounding / casting (likely FALSE NEGATIVE)",
    "wrong_aggregate_value": "B: one number, wrong value (COUNT vs COUNT DISTINCT, SUM vs AVG)",
    "wrong_values_same_shape": "B: right shape, wrong values (wrong filter, join or table)",
}


def classify_error(predicted_sql, predicted_result, gold_rows):
    """Return 'correct' or one of the 18 class names.

    predicted_result = the dict from db.execute_sql (ok, rows, error).
    """
    if not predicted_sql or not predicted_sql.strip():
        return "empty_generation"
    if not predicted_result["ok"]:
        message = (predicted_result["error"] or "").lower()
        if "no such column" in message:
            return "no_such_column"
        if "no such table" in message:
            return "no_such_table"
        if "ambiguous column" in message:
            return "ambiguous_column"
        if "syntax error" in message or "incomplete input" in message or "unrecognized token" in message:
            return "syntax_error"
        if "no such function" in message:
            return "no_such_function"
        if "misuse of aggregate" in message or "aggregate functions are not allowed" in message:
            return "misuse_of_aggregate"
        if "timeout" in message or "interrupted" in message:
            return "timeout"
        return "other_execution_error"

    rows = [tuple(r) for r in predicted_result["rows"]]
    gold = [tuple(r) for r in gold_rows]
    if results_match(rows, gold):
        return "correct"
    if not rows:
        return "empty_result"
    if all(v is None for row in rows for v in row):
        return "null_result"
    predicted_width = len(rows[0]) if rows else 0
    gold_width = len(gold[0]) if gold else 0
    if gold and predicted_width != gold_width:
        return "wrong_column_count"
    if gold and set(tuple(sorted(map(str, r))) for r in rows) == set(tuple(sorted(map(str, r))) for r in gold) \
            and set(rows) != set(gold):
        return "column_order_only"
    if gold and {tuple(_normalise_value(v) for v in r) for r in rows} == \
            {tuple(_normalise_value(v) for v in r) for r in gold}:
        return "rounding_or_type_only"
    if len(set(rows)) > len(set(gold)):
        return "too_many_rows"
    if len(set(rows)) < len(set(gold)):
        return "too_few_rows"
    if len(rows) == 1 and len(rows[0]) == 1:
        return "wrong_aggregate_value"
    return "wrong_values_same_shape"


FALSE_NEGATIVE_CLASSES = {"column_order_only", "rounding_or_type_only"}
