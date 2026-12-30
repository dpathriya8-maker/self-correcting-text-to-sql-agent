"""Evaluation harness: run baseline + agent on BIRD questions and score them by EXECUTION.

One JSON line per question goes to reports/results.jsonl, so a crashed run can resume.
"""
import json
import os
import random
import time
from collections import Counter, defaultdict

from .agent import baseline_sql, run_agent
from .db import execute_sql, list_tables, time_sql
from .error_taxonomy import FALSE_NEGATIVE_CLASSES, classify_error
from .metrics import (execution_accuracy, mean_over_questions, pass_at_k, pass_hat_k, r_ves,
                      r_ves_reward, results_match, results_match_lenient, soft_f1, time_ratio,
                      ves_original)
from .schema_linking import linking_recall, tables_in_sql


def load_bird(json_path):
    """Read mini_dev_sqlite.json (a JSON list) or a .jsonl file into a list of dicts."""
    with open(json_path, encoding="utf-8") as handle:
        text = handle.read().strip()
    items = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    for index, item in enumerate(items):                 # field names differ slightly between releases
        item.setdefault("question_id", index)
        item["SQL"] = item.get("SQL") or item.get("sql") or item.get("gold_sql")
        item["difficulty"] = item.get("difficulty", "unknown")
        item["evidence"] = item.get("evidence") or ""
    return items


def db_path_for(db_root, db_id):
    return os.path.join(db_root, db_id, f"{db_id}.sqlite")


def pick_questions(items, db_root, n_questions=50, seed=42):
    """Stratified sample (same difficulty mix as the full set) of questions whose gold SQL runs."""
    rng = random.Random(seed)
    by_level = defaultdict(list)
    for item in items:
        by_level[item["difficulty"]].append(item)
    picked = []
    for level, group in by_level.items():
        rng.shuffle(group)
        share = round(n_questions * len(group) / len(items))
        kept = 0
        for item in group:
            if kept >= share:
                break
            gold = execute_sql(db_path_for(db_root, item["db_id"]), item["SQL"], timeout_seconds=30)
            if gold["ok"]:
                picked.append(item)
                kept += 1
    return picked[:n_questions]


def evaluate_one(item, db_root, llm, graph, ves_repeats=3):
    """Everything we want to know about one question, as a dict."""
    db_path = db_path_for(db_root, item["db_id"])
    gold = execute_sql(db_path, item["SQL"], timeout_seconds=60)
    record = {"question_id": item.get("question_id"), "db_id": item["db_id"],
              "difficulty": item["difficulty"], "question": item["question"],
              "evidence": item["evidence"], "gold_sql": item["SQL"], "gold_rows_count": len(gold["rows"])}

    # ---- baseline: one prompt, full schema
    start = time.perf_counter()
    base_sql = baseline_sql(llm, item["question"], db_path, item["evidence"])
    base_result = execute_sql(db_path, base_sql) if base_sql else {"ok": False, "rows": [], "error": "EmptyGeneration"}
    record.update(baseline_sql=base_sql, baseline_latency=time.perf_counter() - start,
                  baseline_correct=bool(base_result["ok"] and results_match(base_result["rows"], gold["rows"])),
                  baseline_error_class=classify_error(base_sql, base_result, gold["rows"]))

    # ---- agent
    calls_before = getattr(llm, "calls", 0)
    state = run_agent(graph, item["question"], db_path, item["evidence"])
    final_result = execute_sql(db_path, state["final_sql"]) if state.get("final_sql") else \
        {"ok": False, "rows": [], "error": "EmptyGeneration"}
    correct = bool(final_result["ok"] and results_match(final_result["rows"], gold["rows"]))
    error_class = classify_error(state.get("final_sql", ""), final_result, gold["rows"])
    candidates = [{"sql": c["sql"], "ok": c["ok"], "error": c["error"], "repairs": c["repairs"],
                   "path": c.get("path"),
                   "correct": bool(c["ok"] and results_match(c["rows"], gold["rows"]))}
                  for c in state["candidates"]]
    all_tables = list(list_tables(db_path))
    gold_tables = tables_in_sql(item["SQL"], all_tables)
    record.update(final_sql=state.get("final_sql"), correct=correct, error_class=error_class,
                  lenient_correct=bool(final_result["ok"] and results_match_lenient(final_result["rows"], gold["rows"])),
                  soft_f1=soft_f1([tuple(r) for r in final_result["rows"]], [tuple(r) for r in gold["rows"]]),
                  candidates=candidates, n_candidates=len(candidates),
                  n_correct_candidates=sum(c["correct"] for c in candidates),
                  vote_share=state.get("vote_share"), repair_rounds=state.get("iteration", 0),
                  check_passed=state.get("check_passed"), latency_seconds=state["latency_seconds"],
                  llm_calls=getattr(llm, "calls", 0) - calls_before, trace=state.get("trace", []),
                  linked_tables=state.get("linked_tables", []), gold_tables=gold_tables,
                  linking_recall=linking_recall(state.get("linked_tables") or all_tables, gold_tables))

    # ---- efficiency (only for correct answers): gold_time / predicted_time
    ratio = 0.0
    if correct:
        gold_times = [time_sql(db_path, item["SQL"], repeats=1) or 0 for _ in range(ves_repeats)]
        pred_times = [time_sql(db_path, state["final_sql"], repeats=1) or 0 for _ in range(ves_repeats)]
        ratio = time_ratio(gold_times, pred_times)
    record.update(time_ratio=ratio, r_ves_reward=r_ves_reward(ratio, correct))
    return record


def run_evaluation(items, db_root, llm, graph, out_path="reports/results.jsonl"):
    """Evaluate every item, skipping ones already in out_path (resume after a crash)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as handle:
            done = {json.loads(line)["question_id"] for line in handle if line.strip()}
    for number, item in enumerate(items, 1):
        if item.get("question_id") in done:
            continue
        try:
            record = evaluate_one(item, db_root, llm, graph)
        except Exception as error:                          # never lose the whole run to one question
            record = {"question_id": item.get("question_id"), "db_id": item["db_id"],
                      "difficulty": item["difficulty"], "correct": False, "baseline_correct": False,
                      "error_class": "other_execution_error", "crash": repr(error)}
        with open(out_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        print(f"[{number}/{len(items)}] {item['db_id']:<24} agent={'OK ' if record.get('correct') else 'X  '}"
              f"baseline={'OK' if record.get('baseline_correct') else 'X'}  "
              f"{record.get('error_class')}  {record.get('latency_seconds', 0):.1f}s", flush=True)


def summarise(records, ks=(1, 2, 3, 5)):
    """Turn per-question records into the headline numbers (saved as reports/summary.json)."""
    ok = [r for r in records if "candidates" in r]
    n_list = [r["n_candidates"] for r in ok]
    c_list = [r["n_correct_candidates"] for r in ok]
    summary = {
        "n_questions": len(records),
        "baseline_EX": execution_accuracy(r["baseline_correct"] for r in records),
        "agent_EX": execution_accuracy(r["correct"] for r in records),
        "agent_EX_lenient": execution_accuracy(r.get("lenient_correct", False) for r in records),
        "agent_soft_f1": sum(r.get("soft_f1", 0) for r in records) / max(len(records), 1),
        "pass@k": {k: mean_over_questions(pass_at_k, n_list, c_list, k) for k in ks if k <= min(n_list or [0])},
        "pass^k": {k: mean_over_questions(pass_hat_k, n_list, c_list, k) for k in ks if k <= min(n_list or [0])},
        "R_VES": r_ves(r.get("r_ves_reward", 0) for r in records),
        "VES_original": ves_original([r["correct"] for r in records], [r.get("time_ratio", 0) for r in records]),
        "mean_latency_s": sum(r.get("latency_seconds", 0) for r in records) / max(len(records), 1),
        "mean_llm_calls": sum(r.get("llm_calls", 0) for r in records) / max(len(records), 1),
        "share_needing_repair": sum(r.get("repair_rounds", 0) > 0 for r in records) / max(len(records), 1),
        "schema_linking_recall": sum(r.get("linking_recall", 0) for r in ok) / max(len(ok), 1),
        "error_classes": dict(Counter(r["error_class"] for r in records if not r["correct"])),
        "likely_false_negatives": sum(r.get("error_class") in FALSE_NEGATIVE_CLASSES for r in records),
        "EX_by_difficulty": {},
        # diversity + linking precision (used in the ablation)
        "mean_distinct_sql_per_question": sum(len({c["sql"] for c in r["candidates"]}) for r in ok) / max(len(ok), 1),
        "share_all_candidates_identical": sum(len({c["sql"] for c in r["candidates"]}) == 1 for r in ok) / max(len(ok), 1),
        "mean_tables_kept": sum(len(r.get("linked_tables") or []) for r in ok) / max(len(ok), 1),
        "accuracy_by_path": {},
    }
    by_path = defaultdict(list)
    for r in ok:
        for c in r["candidates"]:
            if c.get("path"):
                by_path[c["path"]].append(c["correct"])
    summary["accuracy_by_path"] = {path: sum(v) / len(v) for path, v in by_path.items()}
    by_level = defaultdict(list)
    for r in records:
        by_level[r["difficulty"]].append(r)
    for level, group in by_level.items():
        summary["EX_by_difficulty"][level] = {
            "n": len(group), "baseline": execution_accuracy(r["baseline_correct"] for r in group),
            "agent": execution_accuracy(r["correct"] for r in group)}
    return summary
