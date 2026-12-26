import glob
import re

import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

MODEL = "openai/gpt-oss-120b"
st.set_page_config(page_title="NLP Assistant", page_icon="💬")


def tok(s):
    return re.findall(r"\w+", s.lower())


@st.cache_resource(show_spinner="Preparing the document...")
def build_index():
    """Read every PDF next to app.py; one chunk per numbered question."""
    chunks = []
    for path in glob.glob("*.pdf"):
        text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        text = re.sub(r"(?m)^.*linkedin\.com/in/.*$", "", text)
        parts = re.split(r"(?m)^(?=[ \t]*Q[ \t]?\d+\b)", text)
        if len(parts) < 10:  # not a Q&A file: fixed-size pieces with overlap
            parts = [text[i:i + 1000] for i in range(0, len(text), 800)]
        chunks += [p.strip() for p in parts if p.strip()]
    if not chunks:
        return None
    embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
    vectors = np.array(list(embedder.embed(chunks)))
    return chunks, embedder, vectors, BM25Okapi([tok(c) for c in chunks])


def retrieve(query, k=4):
    chunks, embedder, vectors, bm25 = build_index()
    similarity = vectors @ next(iter(embedder.query_embed(query)))
    score = {}
    for ranking in (np.argsort(-similarity)[:10], np.argsort(-bm25.get_scores(tok(query)))[:10]):
        for rank, i in enumerate(ranking):
            score[int(i)] = score.get(int(i), 0) + 1 / (60 + rank)
    best = sorted(score, key=score.get, reverse=True)
    asked = set(re.findall(r"\bq\s?(\d+)\b", query.lower()))
    exact = [i for i, c in enumerate(chunks)
             if (m := re.match(r"Q\s?(\d+)", c)) and m.group(1) in asked]
    return [chunks[i] for i in (exact + [i for i in best if i not in exact])[:k]]


def answer(question, history):
    previous = [m["content"] for m in history if m["role"] == "user"][-1:]
    short = len(question.split()) < 5 and not re.search(r"\bq\s?\d+", question.lower())
    search = " ".join(previous + [question]) if short else question
    context = "\n\n".join(retrieve(search))
    system = ("Answer only from the context. If the answer is not there, say you don't know. "
              "Reply in the user's language.\n\nContext:\n" + context)
    stream = Groq(api_key=st.secrets["GROQ_API_KEY"]).chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}, *history[-4:],
                  {"role": "user", "content": question}],
        temperature=0,
        stream=True,
    )
    for part in stream:
        yield part.choices[0].delta.content or ""


# Optional password: set APP_PASSWORD in Secrets
password = st.secrets.get("APP_PASSWORD")
if password and st.text_input("Password", type="password") != password:
    st.stop()

st.title("💬 NLP Assistant")
if build_index() is None:
    st.error("No readable PDF found. Put your PDF next to app.py.")
    st.stop()

history = st.session_state.setdefault("history", [])
if st.sidebar.button("Clear chat"):
    history.clear()
for m in history:
    st.chat_message(m["role"]).write(m["content"])

if question := st.chat_input("Ask a question"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(answer(question, history))
        except Exception as e:
            print(e)
            st.error("The assistant is busy or not set up correctly. Please try again in a minute.")
            st.stop()
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
