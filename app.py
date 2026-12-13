"""Streamlit chat UI.  Run:  streamlit run app.py"""
import streamlit as st

from rag import AVAILABLE_MODELS, MIN_SCORE
from shared import get_default_pipeline, get_uploaded_pipeline

st.set_page_config(page_title="FAQ RAG Chatbot", page_icon="🤖")
st.title("🤖 Dataset FAQ Chatbot (RAG)")
st.caption("Answers only from the supplied dataset. Otherwise it says it cannot find the information.")

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("LLM (via Groq)", AVAILABLE_MODELS)
    top_k = st.slider("Top-k records to retrieve", 1, 5, 3)
    show_sources = st.checkbox("Show retrieved sources", value=True)
    use_history = st.checkbox("Use conversation history", value=True)
    st.divider()
    st.subheader("Dataset")
    uploaded = st.file_uploader(
        "Upload your own dataset (CSV or JSON with 'question' and 'answer' columns)", type=["csv", "json"]
    )

try:
    rag = get_uploaded_pipeline(uploaded.getvalue(), uploaded.name) if uploaded else get_default_pipeline()
except Exception as e:  # missing data file, bad columns, empty file ...
    st.error(f"Could not load the dataset: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.session_state.get("dataset_name") != rag.name:  # dataset changed: start a fresh chat
    st.session_state.dataset_name = rag.name
    st.session_state.messages = []

with st.sidebar:
    st.markdown(f"**Using:** `{rag.name}`")
    st.markdown(f"**Rows:** {len(rag.df)}")
    st.markdown(f"**Similarity cut-off:** `{MIN_SCORE}`")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def render_sources(hits):
    with st.expander("Retrieved sources"):
        for n, h in enumerate(hits, 1):
            status = "✅ used" if h.get("used") else "⛔ below cut-off"
            st.markdown(f"**[{n}] Row {h['id']}** | similarity `{h['score']:.3f}` | {status}")
            if h.get("category"):
                st.caption(f"Category: {h['category']}")
            st.markdown(f"Q: {h['question']}")
            st.markdown(f"A: {h['answer']}")
            st.divider()


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and show_sources and m.get("hits"):
            render_sources(m["hits"])

if prompt := st.chat_input("Ask a question about the dataset..."):
    history = list(st.session_state.messages) if use_history else None  # messages before this question
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, hits = rag.ask(prompt, k=top_k, history=history, model=model)
            except Exception as e:  # noqa: BLE001
                answer, hits = f"Error: {e}", []
        st.markdown(answer)
        if show_sources and hits:
            render_sources(hits)
    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
