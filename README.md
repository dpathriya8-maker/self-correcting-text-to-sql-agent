![An agent that fixes its own SQL: 53 questions fixed, 12 broken, out of 498](docs/cover.png)

# Self-Correcting Text-to-SQL Agent

Ask a database a question in plain English. The agent writes the SQL, runs it, fixes its own errors and returns the answer.

**Result: 53.2% execution accuracy against 45.0% for a single prompt**, on 498 questions from the BIRD Mini-Dev benchmark, using a free 7B open model (Qwen2.5-Coder-7B).

`LangGraph` · `Ollama` · `SQLite` · `Streamlit` · `pytest`

![Demo: the agent answers a question and shows what each node did](docs/demo.png)

*The demo above uses a scripted stand-in model, so it runs without a GPU. The first SQL is wrong on purpose to show the repair loop.*

## The project in 20 seconds

<p>
<img src="docs/demo.gif" width="49%" alt="Animation: a query fails on a wrong column name, the agent reads the error and repairs it, then scores 53.2% on 498 questions">
<a href="docs/poster.png"><img src="docs/poster.png" width="49%" alt="Poster: the problem, what I built and the result. The agent gets 53.2% right on 498 questions, against 45.0% for a single prompt"></a>
</p>

## The problem

A language model can write SQL that looks right but fails: it invents a column, joins too many tables, or returns nothing. One prompt gives no chance to notice. This agent runs its own SQL and uses the result to correct itself.

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[1 Schema linker<br/>keep useful tables]
    A --> B[2 Planner<br/>3 different plans]
    B --> C[3 Generator<br/>5 candidate SQLs]
    C --> D[4 Executor<br/>read-only, 30 s limit]
    D -- error --> R[7 Repairer<br/>sees the exact error]
    R --> D
    D -- ran --> E[5 Voter<br/>groups equal results]
    E --> F[6 Checker<br/>empty or all NULL?]
    F -- suspicious --> R
    F -- ok --> Z[Answer]
```

The repair loop runs at most twice, so it always stops.

## Results

498 of the 500 BIRD Mini-Dev questions, 11 SQLite databases. Two were left out because their reference SQL does not run. An answer counts as correct only when its rows match the reference rows.

| Difficulty | Questions | Single prompt | Agent |
|---|---|---|---|
| Simple | 148 | 58.8% | **67.6%** |
| Moderate | 249 | 43.4% | **51.8%** |
| Challenging | 101 | 28.7% | **35.6%** |
| **All** | **498** | **45.0%** | **53.2%** |

- The agent fixed 53 questions the single prompt got wrong, and broke 12 it got right (McNemar exact test, p < 0.001).
- The design was chosen on 50 of these questions. On the other 448, the score is 45.1% to 53.3%, so the gain is not from tuning on the test set.
- **Cost:** about 10 model calls and 47 seconds per question on a Kaggle T4 GPU, against 1 call for the single prompt.

Raw numbers: [`reports/full_run_summary.json`](reports/full_run_summary.json) and [`reports/full_run_per_question.csv`](reports/full_run_per_question.csv).

## What went wrong first

My first agent **lost** to the single prompt: 38% against 46% on 50 questions. The error report showed two causes. The single plan pushed the model to join too many tables, and the five candidate SQLs were often identical, so voting added nothing.

I then changed the design and tested each version on the same 50 questions:

| Version | Accuracy | What changed |
|---|---|---|
| Original | 38% | One plan, five samples |
| No planner | 50% | Removed the plan |
| Several plans | 52% | Five different routes to an answer |
| **Several plans + hybrid linker** | **56%** | Table selection by words and embeddings |

The single prompt scored 44 to 46% across these runs. With 50 questions these gaps are rough, which is why the final version was run on the full set.

## Limits

- 53.2% is not enough to run without a person checking the answers.
- Voting often misses a correct answer that was available: at least one of the five candidates was right on 65.9% of questions. A better way to choose is the next step.
- Most remaining errors are about meaning, such as a wrong total or an extra column, and not SQL that crashes.
- Only one model was tested.

## Run it

```bash
pip install -r requirements.txt
pytest                                  # 100 test cases, no GPU needed
streamlit run app/streamlit_app.py      # choose "Fake demo LLM" to run without a model
```

The demo app runs the simpler original design (one plan). The benchmark used the final design: `plan_mode="multi"` and `link_mode="hybrid"` in `build_agent`.

To use a real model, install [Ollama](https://ollama.com), run `ollama pull qwen2.5-coder:3b`, and pick it in the sidebar.

To repeat the benchmark, open `notebooks/bird_evaluation_kaggle.ipynb` on Kaggle with GPU T4 x2 and internet on. The full run took about 7 hours.

## Project structure

| Path | What it does |
|---|---|
| `src/agent.py` | The 7-node LangGraph agent and the single-prompt baseline |
| `src/schema_linking.py` | Picks the tables a question needs |
| `src/db.py` | Runs SQL safely: read-only, one statement, time limit |
| `src/metrics.py` | Execution accuracy, pass@k, pass^k, R-VES |
| `src/error_taxonomy.py` | Sorts failures into 18 classes |
| `src/evaluate.py` | Runs and scores the benchmark |
| `app/streamlit_app.py` | Demo app |
| `tests/` | 100 test cases |

## Data

[BIRD Mini-Dev](https://bird-bench.github.io/) is not included here. The notebook downloads it.
