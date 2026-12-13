"""Runs tests/test_set.json through the chatbot and writes tests/test_report.md and tests/test_results.csv.

Run from the project folder:
    python tests/run_tests.py
    python tests/run_tests.py --model openai/gpt-oss-20b     # try another LLM
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import evaluate, to_markdown  # noqa: E402
from rag import DEFAULT_MODEL, RAGPipeline  # noqa: E402

HERE = Path(__file__).parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    tests = json.loads((HERE / "test_set.json").read_text(encoding="utf-8"))
    rag = RAGPipeline()
    df = evaluate(rag, tests, model=args.model, progress=lambda i, n: print(f"  {i}/{n} done", end="\r"))
    df.to_csv(HERE / "test_results.csv", index=False)
    report = to_markdown(df, args.model)
    (HERE / "test_report.md").write_text(report, encoding="utf-8")
    print()
    print(report)
