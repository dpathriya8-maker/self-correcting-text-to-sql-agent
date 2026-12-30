"""Tests for the LangGraph agent wiring, using a FakeLLM (no GPU, runs in 1 second)."""
from src.agent import build_agent, result_key, run_agent
from src.llm import FakeLLM

GOOD = ("```sql\nSELECT c.city, SUM(o.amount) AS spent FROM customers c JOIN orders o "
        "ON c.customer_id = o.customer_id WHERE o.order_date LIKE '2026%' "
        "GROUP BY c.city ORDER BY spent DESC LIMIT 1\n```")
TYPO = GOOD.replace("SUM(o.amount)", "SUM(o.total_amount)")             # invented column
NO_YEAR = GOOD.replace("WHERE o.order_date LIKE '2026%' ", "")           # forgot the filter -> 2400
MAX = GOOD.replace("SUM(o.amount)", "MAX(o.amount)")                     # wrong aggregate -> Mumbai
EMPTY = GOOD.replace("'2026%'", "'2030%'")                               # runs, returns no rows
QUESTION = "Which city's customers spent the most in 2026?"


def make_llm(sql_answers, repair_answers=(GOOD,)):
    return FakeLLM([("REPAIR TASK", list(repair_answers)),
                    ("PLAN TASK", ["1. join customers and orders 2. filter 2026 3. sum by city"]),
                    ("SQL TASK", list(sql_answers))])


def test_repair_loop_fixes_invented_column(toy_db):
    graph = build_agent(make_llm([TYPO]), n_samples=1)
    state = run_agent(graph, QUESTION, toy_db)
    assert state["final_rows"] == [("Delhi", 1500.0)] and state["iteration"] == 1


def test_repair_loop_stops_at_max_repairs(toy_db):
    graph = build_agent(make_llm([TYPO], repair_answers=[TYPO]), n_samples=1, max_repairs=2)
    state = run_agent(graph, QUESTION, toy_db)
    assert state["iteration"] == 2 and state["check_passed"] is False


def test_voting_picks_majority_result(toy_db):
    graph = build_agent(make_llm([GOOD, GOOD, NO_YEAR, MAX, GOOD]), n_samples=5)
    state = run_agent(graph, QUESTION, toy_db)
    assert state["final_rows"] == [("Delhi", 1500.0)] and state["vote_share"] == 0.6


def test_checker_sends_empty_result_to_repair(toy_db):
    graph = build_agent(make_llm([EMPTY]), n_samples=1)
    state = run_agent(graph, QUESTION, toy_db)
    assert any("returned no rows" in line for line in state["trace"])
    assert state["final_rows"] == [("Delhi", 1500.0)] and state["check_passed"] is True


def test_trace_visits_all_7_node_types(toy_db):
    state = run_agent(build_agent(make_llm([TYPO]), n_samples=1), QUESTION, toy_db)
    visited = {line.split(":")[0] for line in state["trace"]}
    assert visited == {"schema_linker", "planner", "generator", "executor", "repairer", "voter", "checker"}


def test_result_key_ignores_order():
    assert result_key([(1,), (2,)]) == result_key([(2,), (1,)])


# ---------------- ablation modes
def test_multi_plan_mode_uses_5_different_paths(toy_db):
    llm = FakeLLM([("PLAN TASK", ["p-minimal", "p-join", "p-cte"]),
                   ("SQL TASK", [GOOD, GOOD, NO_YEAR, GOOD, MAX])])
    state = run_agent(build_agent(llm, n_samples=5, plan_mode="multi"), QUESTION, toy_db)
    assert [c["path"] for c in state["candidates"]] == ["baseline", "direct", "minimal", "join", "cte"]
    assert state["final_rows"] == [("Delhi", 1500.0)] and state["vote_share"] == 0.6 and len(state["plans"]) == 3


def test_no_planner_mode_skips_the_plan_call(toy_db):
    llm = FakeLLM([("PLAN TASK", ["should not be used"]), ("SQL TASK", [GOOD])])
    state = run_agent(build_agent(llm, n_samples=1, plan_mode="none"), QUESTION, toy_db)
    assert state["plan"] == "" and not any("PLAN TASK" in prompt for prompt in llm.prompts)
