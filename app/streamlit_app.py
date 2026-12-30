"""Streamlit demo: type a question, watch the 7-node agent answer it.

Run from the project folder:
    streamlit run app/streamlit_app.py
LLM choices: 'Fake demo LLM' (no GPU, scripted) or any Ollama model you pulled (e.g. qwen2.5-coder:3b).
"""
import sys
from pathlib import Path

import pandas as pd                         # [library] tables
import streamlit as st                      # [library] the web UI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import build_agent, run_agent          # noqa: E402
from src.llm import FakeLLM, OllamaLLM                # noqa: E402
from src.toy_db import build_toy_shop                 # noqa: E402

st.set_page_config(page_title="Text-to-SQL agent", layout="wide")
st.title("Self-correcting Text-to-SQL agent")
st.caption("Schema linking → plan → 5 candidate SQLs → execute → self-repair → vote → check")

# ---------------- sidebar: database + model
default_db = ROOT / "data" / "toy_shop.db"
if not default_db.exists():
    build_toy_shop(default_db)
db_path = st.sidebar.text_input("SQLite database path", str(default_db))
model_choice = st.sidebar.selectbox("LLM", ["Fake demo LLM (no GPU)", "qwen2.5-coder:3b", "qwen2.5-coder:7b",
                                            "qwen2.5-coder:1.5b"])
n_samples = st.sidebar.slider("Candidates (self-consistency)", 1, 5, 3)
max_repairs = st.sidebar.slider("Max repair rounds", 0, 3, 2)

DEMO_SQL = ("```sql\nSELECT c.city, SUM(o.amount) AS spent FROM customers c JOIN orders o "
            "ON c.customer_id = o.customer_id WHERE o.order_date LIKE '2026%' "
            "GROUP BY c.city ORDER BY spent DESC LIMIT 1\n```")


def make_llm(choice):
    if choice.startswith("Fake"):
        # first candidate invents a column on purpose, so you can SEE the repair loop work
        return FakeLLM([("REPAIR TASK", [DEMO_SQL]),
                        ("PLAN TASK", ["1. join customers to orders on customer_id\n2. keep 2026 orders\n"
                                       "3. sum amount by city\n4. sort descending, take 1"]),
                        ("SQL TASK", [DEMO_SQL.replace("o.amount", "o.total_amount"), DEMO_SQL])])
    return OllamaLLM(model=choice)


question = st.text_input("Ask a question about the database",
                         "Which city's customers spent the most in 2026?")
evidence = st.text_input("Hint / evidence (optional)", "spent = SUM(amount); 2026 = order_date LIKE '2026%'")

if st.button("Ask the agent", type="primary"):
    graph = build_agent(make_llm(model_choice), n_samples=n_samples, max_repairs=max_repairs)
    with st.spinner("Agent working..."):
        try:
            state = run_agent(graph, question, db_path, evidence)
        except Exception as error:                     # e.g. Ollama not running
            st.error(f"Could not run the agent: {error}. Is `ollama serve` running?")
            st.stop()

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Answer")
        if state.get("check_passed"):
            st.success(f"Checker: ok  ·  {state['vote_share']:.0%} of candidates agreed")
        else:
            st.warning(f"Checker: {state.get('check_reason')}")
        st.code(state.get("final_sql", ""), language="sql")
        st.dataframe(pd.DataFrame(state.get("final_rows", [])), width="stretch")
        st.subheader("Candidates")
        st.dataframe(pd.DataFrame([{"sql": c["sql"], "ran": c["ok"], "repairs": c["repairs"],
                                    "error": c["error"], "rows": str(c["rows"][:3])}
                                   for c in state["candidates"]]), width="stretch")
    with right:
        st.subheader("What each node did")
        for line in state["trace"]:
            st.markdown(f"- `{line}`")
        st.metric("Latency", f"{state['latency_seconds']:.2f} s")
        st.metric("Repair rounds", state.get("repair_rounds", 0))
        with st.expander("Plan"):
            st.text(state.get("plan", ""))
        with st.expander("Schema shown to the LLM"):
            st.text(state.get("schema", ""))
