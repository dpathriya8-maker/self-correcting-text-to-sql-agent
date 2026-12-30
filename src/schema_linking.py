"""Schema linking: keep only the tables a question needs.

Method (cheap, no LLM call): score every table by word overlap between
(question + evidence) and (table name, column names, example values),
keep the top tables, then add 'bridge' tables that join them (foreign keys).
"""
import csv
import os
import re
from functools import lru_cache

import numpy as np

from .db import example_values, foreign_keys, list_tables, table_columns

STOPWORDS = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were",
             "what", "which", "who", "how", "many", "much", "list", "give", "show", "with", "by", "from",
             "that", "this", "their", "its", "as", "at", "be", "all", "each", "per", "name", "names",
             "number", "refers", "id", "ids", "please", "among", "between", "has", "have", "had", "did",
             "do", "does", "than", "more", "most", "least", "less", "top", "highest", "lowest"}


def words(text):
    """'SignupDate of customer_id' -> {'signup', 'date', 'customer'}  (split camelCase, snake_case)."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))          # camelCase -> camel Case
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    out = set()
    for token in tokens:
        if token in STOPWORDS or len(token) < 2:
            continue
        out.add(token)
        if token.endswith("s") and len(token) > 3:
            out.add(token[:-1])                                     # 'customers' also matches 'customer'
    return out


def score_tables(db_path, question, evidence=""):
    """{'orders': 3.0, 'customers': 2.0, 'products': 0.0}: higher = more likely needed."""
    query_words = words(question + " " + evidence)
    raw_text = (question + " " + evidence).lower()
    scores = {}
    for table in list_tables(db_path):
        score = 2.0 * len(words(table) & query_words)               # table name match counts double
        for column, _ in table_columns(db_path, table):
            score += len(words(column) & query_words)               # column name match
            if f"{column.lower()}" in raw_text and len(column) > 3:
                score += 1.0                                        # exact column mention in evidence
            for value in example_values(db_path, table, column):
                if len(value) > 3 and value.lower() in raw_text:
                    score += 1.5                                    # a real cell value is mentioned
        scores[table] = score
    return scores


@lru_cache(maxsize=64)
def table_descriptions(db_path):
    """One text per table: name + columns + BIRD's column descriptions (database_description/<table>.csv).

    'A3' means nothing to an embedding model, but its description 'region' does.
    """
    folder = os.path.join(os.path.dirname(db_path), "database_description")
    files = {f.lower(): os.path.join(folder, f) for f in os.listdir(folder)} if os.path.isdir(folder) else {}
    texts = {}
    for table in list_tables(db_path):
        parts = [table.replace("_", " ")] + [column for column, _ in table_columns(db_path, table)]
        path = files.get(f"{table.lower()}.csv")
        if path:
            for encoding in ("utf-8-sig", "latin-1"):
                try:
                    with open(path, encoding=encoding) as handle:
                        for row in csv.DictReader(handle):
                            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                            for field in ("column_name", "column_description", "value_description"):
                                if row.get(field):
                                    parts.append(row[field][:150])
                    break
                except UnicodeDecodeError:
                    continue
        texts[table] = " | ".join(parts)[:2000]
    return texts


_table_vector_cache = {}                                            # db_path -> (tables, matrix)


def semantic_scores(db_path, question, evidence, embedder):
    """Cosine similarity between the question and each table's description text.

    embedder = any function: list of texts -> numpy array of NORMALISED vectors
    (on Kaggle: a sentence-transformers model, e.g. all-MiniLM-L6-v2).
    """
    if db_path not in _table_vector_cache:
        texts = table_descriptions(db_path)
        tables = list(texts)
        _table_vector_cache[db_path] = (tables, np.asarray(embedder([texts[t] for t in tables])))
    tables, matrix = _table_vector_cache[db_path]
    query_vector = np.asarray(embedder([question + " " + evidence]))[0]
    similarities = matrix @ query_vector                            # dot product of unit vectors = cosine
    return dict(zip(tables, similarities.tolist()))


def hybrid_scores(db_path, question, evidence, embedder, weight=0.5):
    """0.5 x (word-overlap score / max) + 0.5 x (semantic score, min-max scaled): like BM25 + dense in RAG."""
    lexical = score_tables(db_path, question, evidence)
    semantic = semantic_scores(db_path, question, evidence, embedder)
    lexical_max = max(lexical.values()) or 1.0
    low, high = min(semantic.values()), max(semantic.values())
    return {t: (1 - weight) * lexical[t] / lexical_max
               + weight * ((semantic[t] - low) / (high - low) if high > low else 0.0)
            for t in lexical}


def link_schema(db_path, question, evidence="", max_tables=4, keep_all_if_at_most=4, mode="lexical",
                embedder=None):
    """Return the list of tables to show the LLM.

    mode="lexical": word overlap, keep top 4 (the original version).
    mode="hybrid" : word overlap + embeddings, keep only top 3 (fewer tables -> less over-joining).
    """
    all_tables = list(list_tables(db_path))
    if len(all_tables) <= keep_all_if_at_most:
        return all_tables                                           # tiny DB: no point in filtering
    chosen = None
    if mode == "hybrid" and embedder is not None:
        try:
            scores = hybrid_scores(db_path, question, evidence, embedder)
            ranked = sorted(all_tables, key=lambda t: scores[t], reverse=True)
            chosen = ranked[:min(max_tables, 3)]
        except Exception as error:                              # never lose a question to the embedder
            print("hybrid linking failed, using lexical:", repr(error)[:120])
    if chosen is None:
        scores = score_tables(db_path, question, evidence)
        ranked = sorted(all_tables, key=lambda t: scores[t], reverse=True)
        chosen = [t for t in ranked if scores[t] > 0][:max_tables] or ranked[:2]
    # bridge tables: anything linked by a foreign key to two chosen tables
    for table in all_tables:
        if table in chosen:
            continue
        neighbours = {other for _, other, _ in foreign_keys(db_path, table)}
        neighbours |= {t for t in chosen if any(o == table for _, o, _ in foreign_keys(db_path, t))}
        if len(neighbours & set(chosen)) >= 2:
            chosen.append(table)
    return chosen


def tables_in_sql(sql, all_tables):
    """Tables a (gold) SQL uses: used to measure schema-linking recall."""
    sql_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql.replace("`", " ").replace('"', " ")))
    lower_words = {w.lower() for w in sql_words}
    return [t for t in all_tables if t.lower() in lower_words]


def linking_recall(chosen_tables, gold_tables):
    """Share of gold tables we kept: 2 of 2 -> 1.0, 1 of 2 -> 0.5. Missing one = the SQL can't be right."""
    if not gold_tables:
        return 1.0
    return len(set(chosen_tables) & set(gold_tables)) / len(set(gold_tables))
