"""Step 1 + 2: Load the FAQ dataset and clean it.

Usage:
    python prepare_data.py                      # downloads codegood/YU_QA from Hugging Face
    python prepare_data.py --input my_file.csv  # use a local CSV/JSON instead

Output: data/faq.csv with columns: id, question, answer (and category, if the source has one)
"""
import argparse
import re
from pathlib import Path

import pandas as pd

OUT_PATH = Path(__file__).parent / "data" / "faq.csv"
HF_DATASET = "codegood/YU_QA"


def load_raw(input_path: str | None) -> pd.DataFrame:
    if input_path:
        p = Path(input_path)
        if p.suffix.lower() == ".json":
            return pd.read_json(p)
        if p.suffix.lower() == ".parquet":
            return pd.read_parquet(p)
        return pd.read_csv(p)
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET)
    split = "train" if "train" in ds else list(ds.keys())[0]
    return ds[split].to_pandas()


def find_columns(df: pd.DataFrame) -> tuple[str, str]:
    lower = {c.lower().strip(): c for c in df.columns}
    q = next((lower[k] for k in ("question", "questions", "q") if k in lower), None)
    a = next((lower[k] for k in ("answer", "answers", "a", "response") if k in lower), None)
    if q is None or a is None:
        raise ValueError(f"Could not find question/answer columns in {list(df.columns)}")
    return q, a


def find_category(df: pd.DataFrame, exclude: set[str]) -> str | None:
    lower = {c.lower().strip(): c for c in df.columns if c not in exclude}
    return next((lower[k] for k in ("category", "topic", "tag") if k in lower), None)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    qcol, acol = find_columns(df)
    ccol = find_category(df, {qcol, acol})
    cols = [qcol, acol] + ([ccol] if ccol else [])
    renames = {qcol: "question", acol: "answer"}
    if ccol:
        renames[ccol] = "category"
    df = df[cols].rename(columns=renames)
    stats = {"raw_rows": len(df)}

    df = df.replace(r"^\s*$", pd.NA, regex=True).dropna(subset=["question", "answer"])
    stats["after_missing_removed"] = len(df)

    df["question"] = df["question"].map(normalize)
    df["answer"] = df["answer"].map(normalize)
    if "category" in df.columns:
        df["category"] = df["category"].fillna("").map(normalize)

    key = df["question"].str.lower().str.replace(r"[^\w\s]", "", regex=True)
    df = df.loc[~key.duplicated()]
    stats["after_duplicates_removed"] = len(df)

    df = df.drop_duplicates(subset=["answer", "question"]).reset_index(drop=True)
    df.insert(0, "id", range(len(df)))

    print("Cleaning summary:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  final_rows: {len(df)}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="Local CSV/JSON/Parquet file (optional)")
    args = ap.parse_args()

    raw = load_raw(args.input)
    cleaned = clean(raw)
    OUT_PATH.parent.mkdir(exist_ok=True)
    cleaned.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(cleaned)} rows to {OUT_PATH}")
