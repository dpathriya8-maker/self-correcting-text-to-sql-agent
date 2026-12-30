"""The 7-node self-correcting Text-to-SQL agent, built on LangGraph.

An iterative generate -> execute -> repair loop, bounded by iteration / max_iteration:

  START -> schema_linker -> planner -> generator -> executor --(crash & iteration < max_iteration)--> repairer
                                                       |    ^_____________________________________________|
                                                       v
                                                     voter -> checker --(empty/odd & iteration < max_iteration)--> repairer
                                                                 |
                                                                 v
                                                                END
"""
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .db import execute_sql, schema_text
from .llm import extract_sql
from .prompts import (BASELINE_PROMPT, MULTI_PLAN_PROMPT, PLAN_PROMPT, PLAN_STYLES, REPAIR_PROMPT,
                      SQL_PROMPT)
from .schema_linking import link_schema

# ---------------------------------------------------------------- settings (set by build_agent)
model = None                         # the LLM (OllamaLLM on Kaggle, FakeLLM in tests)
settings = {"n_samples": 5, "sample_temperature": 0.7, "parallel": False,
            "timeout_seconds": 30.0, "use_schema_linking": True,
            "plan_mode": "single",           # "single" (original) | "none" (no planner) | "multi" (diverse plans)
            "link_mode": "lexical",          # "lexical" (original) | "hybrid" (words + embeddings)
            "embedder": None}                # function: texts -> normalised vectors (needed for "hybrid")


# ---------------------------------------------------------------- 1. the state
class SQLState(TypedDict, total=False):
    question: str                    # "Which city's customers spent the most in 2026?"
    evidence: str                    # BIRD hint, e.g. "spent = SUM(amount)"
    db_path: str                     # which SQLite file
    linked_tables: list              # filled by schema_linker
    schema: str                      # schema text shown to the LLM
    plan: str                        # filled by planner
    plans: list                      # multi-plan mode: one plan per style (minimal, join, cte)
    candidates: list                 # [{"sql", "ok", "rows", "error", "repairs"}, ...]
    iteration: int                   # how many repair rounds so far
    max_iteration: int               # repair budget, e.g. 2 -> the loop can never run forever
    final_sql: str
    final_rows: list
    vote_share: float                # 3 of 5 agreed -> 0.6
    check_passed: bool
    check_reason: str
    trace: Annotated[list, operator.add]   # every node APPENDS one line


# ---------------------------------------------------------------- 2. the nodes (one function each)
def schema_linker(state: SQLState):
    if settings["use_schema_linking"]:
        tables = link_schema(state["db_path"], state["question"], state.get("evidence", ""),
                             mode=settings["link_mode"], embedder=settings["embedder"])
    else:
        tables = None
    schema = schema_text(state["db_path"], tables)
    return {"linked_tables": list(tables or []), "schema": schema, "iteration": 0,
            "trace": [f"schema_linker: kept {tables or 'all tables'}"]}


def call_many(jobs):
    """jobs = [(prompt, temperature, seed), ...] -> replies, in parallel on Kaggle."""
    if settings["parallel"] and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            return list(pool.map(lambda job: model.generate(job[0], temperature=job[1], seed=job[2]), jobs))
    return [model.generate(prompt, temperature=t, seed=seed) for prompt, t, seed in jobs]


def planner(state: SQLState):
    if settings["plan_mode"] == "none":                       # ablation: no planner at all
        return {"plan": "", "plans": [], "trace": ["planner: skipped (plan_mode=none)"]}
    if settings["plan_mode"] == "multi":                      # different APPROACHES, not rewordings
        jobs = [(MULTI_PLAN_PROMPT.format(style=PLAN_STYLES[style], schema=state["schema"],
                                          evidence=state.get("evidence", ""), question=state["question"]), 0.0, 0)
                for style in PLAN_STYLES]
        plans = [reply.strip() for reply in call_many(jobs)]
        return {"plan": plans[0], "plans": plans,
                "trace": [f"planner: {len(plans)} plans ({', '.join(PLAN_STYLES)})"]}
    prompt = PLAN_PROMPT.format(schema=state["schema"], evidence=state.get("evidence", ""),
                                question=state["question"])
    plan = model.generate(prompt, temperature=0.0, seed=0).strip()
    return {"plan": plan, "plans": [plan], "trace": [f"planner: {plan[:80]!r}"]}


def generator(state: SQLState):
    evidence = state.get("evidence", "")
    if settings["plan_mode"] == "multi":
        # 5 DIFFERENT paths, all greedy: baseline prompt (full schema), direct (linked schema), 3 plan styles
        full_schema = schema_text(state["db_path"])
        jobs = [(BASELINE_PROMPT.format(schema=full_schema, evidence=evidence, question=state["question"]), 0.0, 0),
                (BASELINE_PROMPT.format(schema=state["schema"], evidence=evidence, question=state["question"]), 0.0, 0)]
        jobs += [(SQL_PROMPT.format(schema=state["schema"], evidence=evidence, plan=plan,
                                    question=state["question"]), 0.0, 0) for plan in state["plans"]]
        paths = ["baseline", "direct"] + list(PLAN_STYLES)
        jobs, paths = jobs[:settings["n_samples"]], paths[:settings["n_samples"]]
    else:
        if settings["plan_mode"] == "none":
            prompt = BASELINE_PROMPT.format(schema=state["schema"], evidence=evidence, question=state["question"])
        else:
            prompt = SQL_PROMPT.format(schema=state["schema"], evidence=evidence, plan=state["plan"],
                                       question=state["question"])
        # sample 0 = greedy (temperature 0); samples 1..n-1 = creative (temperature 0.7, different seeds)
        jobs = [(prompt, 0.0, 0)] + [(prompt, settings["sample_temperature"], seed)
                                     for seed in range(1, settings["n_samples"])]
        paths = ["greedy"] + ["sample"] * (len(jobs) - 1)
    replies = call_many(jobs)
    candidates = [{"sql": extract_sql(reply), "ok": None, "rows": [], "error": None, "repairs": 0, "path": path}
                  for reply, path in zip(replies, paths)]
    return {"candidates": candidates, "trace": [f"generator: {len(candidates)} candidates ({', '.join(paths)})"]}


def executor(state: SQLState):
    candidates = []
    for candidate in state["candidates"]:
        candidate = dict(candidate)
        if candidate["ok"] is None:                       # only run new or repaired SQL
            if not candidate["sql"]:
                candidate.update(ok=False, rows=[], error="EmptyGeneration: no SQL found in reply")
            else:
                result = execute_sql(state["db_path"], candidate["sql"], settings["timeout_seconds"])
                candidate.update(ok=result["ok"], rows=result["rows"], error=result["error"])
        candidates.append(candidate)
    failed = sum(not c["ok"] for c in candidates)
    return {"candidates": candidates,
            "trace": [f"executor: {len(candidates) - failed} ran, {failed} failed"]}


def repairer(state: SQLState):
    candidates = []
    fixed = 0
    for index, candidate in enumerate(state["candidates"]):
        candidate = dict(candidate)
        if candidate["ok"] is False or candidate.get("needs_check_repair"):
            problem = candidate["error"] or candidate.get("needs_check_repair")
            prompt = REPAIR_PROMPT.format(schema=state["schema"], question=state["question"],
                                          evidence=state.get("evidence", ""), sql=candidate["sql"],
                                          error=problem)
            reply = model.generate(prompt, temperature=0.0, seed=index)
            candidate.update(sql=extract_sql(reply), ok=None, rows=[], error=None,
                             repairs=candidate["repairs"] + 1, needs_check_repair=None)
            fixed += 1
        candidates.append(candidate)
    iteration = state["iteration"] + 1
    return {"candidates": candidates, "iteration": iteration,
            "trace": [f"repairer: round {iteration}, rewrote {fixed} candidate(s)"]}


def result_key(rows):
    """Rows -> a key for voting. Same SET of rows = same vote, whatever the SQL text."""
    return frozenset(map(tuple, rows))


def voter(state: SQLState):
    good = [c for c in state["candidates"] if c["ok"]]
    if not good:
        return {"final_sql": state["candidates"][0]["sql"], "final_rows": [], "vote_share": 0.0,
                "trace": ["voter: no candidate ran"]}
    votes = {}                                            # result -> positions of candidates
    for position, candidate in enumerate(good):
        votes.setdefault(result_key(candidate["rows"]), []).append(position)
    # most votes wins; tie -> the group containing the earliest (greedy) candidate
    winner_key = max(votes, key=lambda key: (len(votes[key]), -votes[key][0]))
    winner = good[votes[winner_key][0]]
    vote_share = len(votes[winner_key]) / len(state["candidates"])
    return {"final_sql": winner["sql"], "final_rows": winner["rows"], "vote_share": vote_share,
            "trace": [f"voter: {len(votes[winner_key])}/{len(state['candidates'])} agree"]}


def checker(state: SQLState):
    rows = state.get("final_rows", [])
    if not any(c["ok"] for c in state["candidates"]):
        passed, reason = False, "all candidates failed"
    elif len(rows) == 0:
        passed, reason = False, "query ran but returned no rows; check filters and value spelling"
    elif all(value is None for row in rows for value in row):
        passed, reason = False, "query returned only NULLs; check the join and the column"
    else:
        passed, reason = True, "ok"
    update = {"check_passed": passed, "check_reason": reason, "trace": [f"checker: {reason}"]}
    if not passed and state["iteration"] < state["max_iteration"]:
        candidates = []                                   # send the winning SQL back for repair
        for candidate in state["candidates"]:
            candidate = dict(candidate)
            if candidate["sql"] == state.get("final_sql") and candidate["ok"]:
                candidate["needs_check_repair"] = reason
            candidates.append(candidate)
        update["candidates"] = candidates
    return update


# ---------------------------------------------------------------- 3. the routers (conditional edges)
def check_execution(state: SQLState):
    """After the executor: any crash and budget left -> 'repair', else -> 'vote'."""
    any_failed = any(c["ok"] is False for c in state["candidates"])
    if any_failed and state["iteration"] < state["max_iteration"]:
        return "repair"
    return "vote"


def check_answer(state: SQLState):
    """After the checker: suspicious answer and budget left -> 'repair', else -> 'done'."""
    if not state["check_passed"] and state["iteration"] < state["max_iteration"]:
        return "repair"
    return "done"


# ---------------------------------------------------------------- 4. the graph
def build_agent(llm, n_samples=5, max_repairs=2, sample_temperature=0.7, parallel=False,
                timeout_seconds=30.0, use_schema_linking=True, plan_mode="single", link_mode="lexical",
                embedder=None):
    """Store the settings, wire the 7 nodes, return the compiled workflow."""
    global model
    model = llm
    settings.update(n_samples=n_samples, sample_temperature=sample_temperature, parallel=parallel,
                    timeout_seconds=timeout_seconds, use_schema_linking=use_schema_linking,
                    max_iteration=max_repairs, plan_mode=plan_mode, link_mode=link_mode, embedder=embedder)

    graph = StateGraph(SQLState)

    graph.add_node("schema_linker", schema_linker)
    graph.add_node("planner", planner)
    graph.add_node("generator", generator)
    graph.add_node("executor", executor)
    graph.add_node("repairer", repairer)
    graph.add_node("voter", voter)
    graph.add_node("checker", checker)

    graph.add_edge(START, "schema_linker")
    graph.add_edge("schema_linker", "planner")
    graph.add_edge("planner", "generator")
    graph.add_edge("generator", "executor")
    graph.add_conditional_edges("executor", check_execution, {"repair": "repairer", "vote": "voter"})
    graph.add_edge("repairer", "executor")                     # the loop back
    graph.add_edge("voter", "checker")
    graph.add_conditional_edges("checker", check_answer, {"repair": "repairer", "done": END})

    workflow = graph.compile()
    return workflow


def run_agent(workflow, question, db_path, evidence=""):
    """Run one question; returns the final state plus latency in seconds."""
    initial_state = {"question": question, "evidence": evidence, "db_path": db_path,
                     "iteration": 0, "max_iteration": settings.get("max_iteration", 2)}
    start = time.perf_counter()
    final_state = workflow.invoke(initial_state, config={"recursion_limit": 40})
    final_state["latency_seconds"] = time.perf_counter() - start
    return final_state


def baseline_sql(llm, question, db_path, evidence=""):
    """The 'one prompt' baseline: full schema, one greedy answer, no plan / vote / repair."""
    prompt = BASELINE_PROMPT.format(schema=schema_text(db_path), evidence=evidence, question=question)
    return extract_sql(llm.generate(prompt, temperature=0.0, seed=0))
