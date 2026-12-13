"""Evaluation page: runs the test set and compares LLMs side by side."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation import by_type, evaluate, summarize
from rag import AVAILABLE_MODELS
from shared import get_default_pipeline

st.set_page_config(page_title="Evaluation", page_icon="📊")
st.title("📊 Evaluation")
st.caption("Runs the test questions on the default dataset and checks retrieval, grounding and refusals.")

TEST_PATH = Path(__file__).resolve().parent.parent / "tests" / "test_set.json"
if not TEST_PATH.exists():
    st.warning("No test set yet. Run `python tests/build_test_set.py` first.")
    st.stop()

tests = json.loads(TEST_PATH.read_text(encoding="utf-8"))
try:
    rag = get_default_pipeline()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the dataset: {e}")
    st.stop()

models = st.multiselect("LLMs to compare", AVAILABLE_MODELS, default=AVAILABLE_MODELS[:1])
st.write(f"{len(tests)} test questions. Each LLM takes about 1-3 minutes.")

if st.button("Run evaluation", disabled=not models):
    results = {}
    for m in models:
        bar = st.progress(0.0, text=f"Testing {m} ...")
        results[m] = evaluate(rag, tests, model=m, progress=lambda i, n, bar=bar: bar.progress(i / n))
        bar.empty()
    st.session_state["eval_results"] = results

results = st.session_state.get("eval_results")
if results:
    rows = []
    for m, df in results.items():
        s = summarize(df)
        rows.append(
            {
                "LLM": m,
                "Passed": f"{s['passed']}/{s['total']}",
                "Retrieval hit (top-3)": f"{s['retrieval_hits']}/{s['in_dataset']}",
                "Correct refusals": f"{s['refusals_ok']}/{s['out_dataset']}",
            }
        )
    st.subheader("Comparison")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Pass rate by question type")
    merged = None
    for m, df in results.items():
        t = by_type(df).rename(columns={"passed": m})
        merged = t if merged is None else merged.merge(t, on="type", how="outer")
    st.dataframe(merged, hide_index=True, width="stretch")

    for m, df in results.items():
        with st.expander(f"All answers: {m}"):
            st.dataframe(
                df[["no", "type", "question", "expected", "actual", "retrieval_hit", "result"]],
                hide_index=True,
                width="stretch",
            )
