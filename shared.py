"""Pipeline loaders shared by the chat page and the evaluation page (cached by Streamlit)."""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from prepare_data import clean
from rag import RAGPipeline


@st.cache_resource(show_spinner="Loading dataset, embeddings and FAISS index...")
def get_default_pipeline() -> RAGPipeline:
    return RAGPipeline()


@st.cache_resource(show_spinner="Cleaning your dataset and building its index...")
def get_uploaded_pipeline(file_bytes: bytes, filename: str) -> RAGPipeline:
    if Path(filename).suffix.lower() == ".json":
        raw = pd.read_json(io.BytesIO(file_bytes))
    else:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    cleaned = clean(raw)  # same cleaning as prepare_data.py; needs question + answer columns
    return RAGPipeline(df=cleaned, name=filename)
