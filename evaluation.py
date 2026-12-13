"""Evaluation helpers used by tests/run_tests.py and the Streamlit Evaluation page."""
import re
import time

import pandas as pd

from rag import MIN_SCORE, NOT_FOUND


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def overlap(expected: str, actual: str) -> float:
    e = tokens(expected)
    return len(e & tokens(actual)) / len(e) if e else 0.0


def is_refusal(answer: str) -> bool:
    return NOT_FOUND.lower() in answer.lower()


def evaluate(rag, tests: list[dict], model: str | None = None, k: int = 3, delay: float = 1.5,
             progress=None) -> pd.DataFrame:
    """Run every test question through the chatbot and score it.

    In-dataset question  -> PASS if the answer is not a refusal and shares >= 50% of the expected answer's words.
    Out-of-dataset question -> PASS only if the chatbot refuses with the exact fallback sentence.
    """
    rows = []
    for n, t in enumerate(tests, 1):
        expect_refusal = t.get("expect_refusal", str(t["type"]).startswith("out-of-dataset"))
        try:
            answer, hits = rag.ask(t["question"], k=k, model=model)
        except Exception as e:  # noqa: BLE001
            answer, hits = f"ERROR: {e}", []
        refused = is_refusal(answer)
        if expect_refusal:
            retrieval_hit, grounded, passed = "n/a", ("Yes" if refused else "No"), refused
        else:
            retrieval_hit = "Yes" if t.get("row_id") in [h["id"] for h in hits] else "No"
            ok = (not refused) and overlap(t["expected"], answer) >= 0.5
            grounded, passed = ("Yes" if ok else "No"), ok
        rows.append(
            {
                "no": n,
                "type": t["type"],
                "question": t["question"],
                "expected": t["expected"],
                "actual": answer,
                "retrieval_hit": retrieval_hit,
                "correctly_grounded": grounded,
                "result": "PASS" if passed else "FAIL",
                "top_score": round(hits[0]["score"], 3) if hits else None,
            }
        )
        if hits and hits[0]["score"] >= MIN_SCORE:
            time.sleep(delay)  # stay under Groq's free-tier request limit
        if progress:
            progress(n, len(tests))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    in_ds = df[df["retrieval_hit"] != "n/a"]
    out_ds = df[df["retrieval_hit"] == "n/a"]
    return {
        "total": len(df),
        "passed": int((df["result"] == "PASS").sum()),
        "retrieval_hits": int((in_ds["retrieval_hit"] == "Yes").sum()),
        "in_dataset": len(in_ds),
        "refusals_ok": int((out_ds["result"] == "PASS").sum()),
        "out_dataset": len(out_ds),
    }


def by_type(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("type")["result"].apply(lambda s: f"{(s == 'PASS').sum()}/{len(s)}")
    return g.reset_index().rename(columns={"result": "passed"})


def _cell(x, n: int = 150) -> str:
    x = str(x).replace("|", "/").replace("\n", " ")
    return x if len(x) <= n else x[: n - 3] + "..."


def to_markdown(df: pd.DataFrame, model: str | None = None) -> str:
    s = summarize(df)
    lines = [
        "# Test Report",
        "",
        f"LLM: `{model or 'default'}`",
        "",
        f"Total questions: {s['total']} | Passed: {s['passed']} | Failed: {s['total'] - s['passed']}",
        "",
        f"- Retrieval hit rate (in-dataset questions, top-3): {s['retrieval_hits']}/{s['in_dataset']}",
        f"- Correct refusals (out-of-dataset questions): {s['refusals_ok']}/{s['out_dataset']}",
        "",
        "## Pass rate by question type",
        "",
        "| Type | Passed |",
        "|------|--------|",
    ]
    for _, r in by_type(df).iterrows():
        lines.append(f"| {r['type']} | {r['passed']} |")
    lines += [
        "",
        "## All questions",
        "",
        "| # | Type | Question | Expected answer | Actual answer | Retrieval hit | Correctly grounded | Result |",
        "|---|------|----------|-----------------|---------------|---------------|--------------------|--------|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['no']} | {r['type']} | {_cell(r['question'])} | {_cell(r['expected'])} | {_cell(r['actual'])} | "
            f"{r['retrieval_hit']} | {r['correctly_grounded']} | {r['result']} |"
        )
    lines += [
        "",
        "Grounding check: in-dataset answers pass when at least 50% of the expected answer's words appear in the "
        "chatbot answer. Out-of-dataset questions pass only when the chatbot refuses with the exact fallback sentence.",
    ]
    return "\n".join(lines)
