"""Prompt templates. Each starts with a fixed tag (PLAN TASK, SQL TASK, ...) so FakeLLM can route on it."""

PLAN_PROMPT = """PLAN TASK
You are a senior data analyst. Write a short numbered plan (max 5 steps, plain English, NO SQL)
for answering the question with this SQLite database.
Say which tables to join and on which keys, which filters, grouping, ordering and limit.

Schema:
{schema}

Hint (evidence): {evidence}
Question: {question}
Plan:"""

SQL_PROMPT = """SQL TASK
Write ONE SQLite query that answers the question. Use only tables and columns from the schema.
Wrap names containing spaces in double quotes. Return only the SQL inside ```sql ... ```.

Schema:
{schema}

Hint (evidence): {evidence}
Plan:
{plan}

Question: {question}
SQL:"""

REPAIR_PROMPT = """REPAIR TASK
The SQLite query below has a problem. Fix it. Use only tables and columns from the schema.
Return only the corrected SQL inside ```sql ... ```.

Schema:
{schema}

Question: {question}
Hint (evidence): {evidence}

Broken SQL:
{sql}

Problem: {error}
Fixed SQL:"""

BASELINE_PROMPT = """SQL TASK
Write ONE SQLite query that answers the question. Return only the SQL inside ```sql ... ```.

Schema:
{schema}

Hint (evidence): {evidence}
Question: {question}
SQL:"""

# ---------------------------------------------------------------- multi-plan mode
# Each style gives a DIFFERENT approach, so the 5 candidates stop being clones.
PLAN_STYLES = {
    "minimal": "Use the FEWEST tables possible. Add NO filter, join or output column that the question "
               "or the hint does not ask for. Select only the columns the question asks for.",
    "join": "Solve it with explicit JOINs between the needed tables.",
    "cte": "Solve it step by step with a WITH (CTE) or a subquery for the intermediate result.",
}

MULTI_PLAN_PROMPT = """PLAN TASK
You are a senior data analyst. Write a short numbered plan (max 5 steps, plain English, NO SQL)
for answering the question with this SQLite database.
Style rule: {style}

Schema:
{schema}

Hint (evidence): {evidence}
Question: {question}
Plan:"""
