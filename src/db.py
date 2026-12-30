"""Database helpers: run SQL safely (read-only, timeout) and describe the schema for the LLM."""
import sqlite3                      # [library] built-in SQLite driver
import time                         # [library] wall-clock timing for latency and VES
from functools import lru_cache     # [library] remember schema results so we read each DB once
from pathlib import Path


def _read_only_uri(db_path):
    """'C:/x/shop.db' -> 'file:///C:/x/shop.db?mode=ro' so SQLite refuses every write."""
    return Path(db_path).resolve().as_uri() + "?mode=ro"


def execute_sql(db_path, sql, timeout_seconds=30.0, max_rows=10_000):
    """Run ONE query and never crash the caller.

    Returns a dict: ok (bool), rows (list of tuples), columns (list of names),
    error ("OperationalError: no such column: x" or None), seconds (float).
    """
    start = time.perf_counter()
    deadline = start + timeout_seconds
    connection = sqlite3.connect(_read_only_uri(db_path), uri=True, check_same_thread=False)
    # SQLite calls this every 10,000 steps; returning 1 aborts the query -> our timeout
    connection.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
    try:
        cursor = connection.execute(sql)                 # raises if 2+ statements: safety
        rows = cursor.fetchmany(max_rows)                # cap rows so a bad query can't eat RAM
        columns = [d[0] for d in cursor.description] if cursor.description else []
        return {"ok": True, "rows": rows, "columns": columns, "error": None,
                "seconds": time.perf_counter() - start}
    except Exception as error:                           # any SQL problem becomes data, not a crash
        message = str(error)
        if "interrupted" in message:
            message = f"timeout after {timeout_seconds:g}s"
        return {"ok": False, "rows": [], "columns": [], "error": f"{type(error).__name__}: {message}",
                "seconds": time.perf_counter() - start}
    finally:
        connection.close()


def time_sql(db_path, sql, repeats=3, timeout_seconds=30.0):
    """Median run time of a query in seconds (used by VES)."""
    times = []
    for _ in range(repeats):
        result = execute_sql(db_path, sql, timeout_seconds=timeout_seconds)
        if not result["ok"]:
            return None
        times.append(result["seconds"])
    times.sort()
    return times[len(times) // 2]


@lru_cache(maxsize=64)
def list_tables(db_path):
    """All user tables, e.g. ('customers', 'orders', 'products')."""
    result = execute_sql(db_path, "SELECT name FROM sqlite_master WHERE type='table' "
                                  "AND name NOT LIKE 'sqlite_%' ORDER BY name")
    return tuple(row[0] for row in result["rows"])


@lru_cache(maxsize=512)
def table_columns(db_path, table):
    """[('order_id', 'INTEGER'), ('amount', 'REAL'), ...] from PRAGMA table_info."""
    result = execute_sql(db_path, f'PRAGMA table_info("{table}")')
    return tuple((row[1], row[2] or "") for row in result["rows"])


@lru_cache(maxsize=512)
def foreign_keys(db_path, table):
    """[('customer_id', 'customers', 'customer_id'), ...] = (my column, other table, other column)."""
    result = execute_sql(db_path, f'PRAGMA foreign_key_list("{table}")')
    return tuple((row[3], row[2], row[4]) for row in result["rows"])


@lru_cache(maxsize=4096)
def example_values(db_path, table, column, limit=3, max_chars=40):
    """A few distinct non-NULL values, e.g. ('Delhi', 'Mumbai', 'Pune'). Helps the LLM spell values."""
    result = execute_sql(db_path, f'SELECT DISTINCT "{column}" FROM "{table}" '
                                  f'WHERE "{column}" IS NOT NULL LIMIT {limit}', timeout_seconds=5)
    return tuple(str(row[0])[:max_chars] for row in result["rows"])


def schema_text(db_path, tables=None, with_examples=True):
    """Compact schema for the prompt, one line per table:

    orders(order_id INTEGER e.g. 101|102, customer_id INTEGER, ...)  -- FK customer_id -> customers.customer_id
    """
    tables = tables or list_tables(db_path)
    lines = []
    for table in tables:
        parts = []
        for column, column_type in table_columns(db_path, table):
            piece = f'"{column}" {column_type}'.strip() if " " in column else f"{column} {column_type}".strip()
            if with_examples:
                examples = example_values(db_path, table, column)
                if examples:
                    piece += " e.g. " + "|".join(examples)
            parts.append(piece)
        line = f"{table}(" + ", ".join(parts) + ")"
        links = [f"{mine} -> {other}.{theirs or '(primary key)'}"
                 for mine, other, theirs in foreign_keys(db_path, table)]
        if links:
            line += "  -- FK " + "; ".join(links)
        lines.append(line)
    return "\n".join(lines)
