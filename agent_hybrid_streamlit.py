#!/usr/bin/env python3
"""
Streamlit UI for the nn-hack hybrid-RAG agent (dense FAISS + BM25 + RRF, optional
cross-encoder rerank), sharing the same retriever tool as the CLI.

Run:
    streamlit run agent_hybrid_streamlit.py
The 1.77 GB dense index loads once (cached across reruns via st.cache_resource).
"""
import logging
import os
import sys
import time
import streamlit as st

from hybrid_agent_tool import (
    build_agent, build_model, load_credentials, ENHANCED_QUERY, HybridRetrieverTool,
)

st.set_page_config(page_title="Nornickel R&D — Hybrid RAG", page_icon="⛏️", layout="wide")

LOG_LEVEL = os.environ.get("HYBRID_LOG_LEVEL", "DEBUG").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.DEBUG),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("hybrid_streamlit")
AGENT_VERBOSITY = int(os.environ.get("HYBRID_AGENT_VERBOSITY", "2"))
logger.info("Streamlit script started (log_level=%s, agent_verbosity=%d)",
            LOG_LEVEL, AGENT_VERBOSITY)


@st.cache_resource(show_spinner=False)
def get_cfg():
    logger.debug("Loading LLM configuration")
    return load_credentials()


@st.cache_resource(show_spinner="Loading hybrid retriever (1.77 GB index, one-time)…")
def get_tool(k: int, rerank: bool, rerank_pool: int, lang: str | None):
    # engine itself is a process-wide singleton; this only rebuilds the light wrapper
    requested_rerank = rerank
    rerank = False  # Temporary MVP override; retain the UI control for later use.
    logger.warning("Reranker temporarily disabled in code (UI requested=%s)", requested_rerank)
    logger.info("Constructing retriever: k=%d rerank=%s pool=%d lang=%s",
                k, rerank, rerank_pool, lang or "any")
    started = time.perf_counter()
    tool = HybridRetrieverTool(k=k, rerank=rerank, rerank_pool=rerank_pool, lang=lang)
    logger.info("Retriever ready in %.2fs", time.perf_counter() - started)
    return tool


@st.cache_resource(show_spinner=False)
def get_agent_cached(k, rerank, rerank_pool, lang, max_steps):
    from smolagents import CodeAgent
    logger.info("Constructing agent: max_steps=%d verbosity=%d", max_steps, AGENT_VERBOSITY)
    tool = get_tool(k, rerank, rerank_pool, lang)
    return CodeAgent(tools=[tool], model=build_model(get_cfg()),
                     max_steps=max_steps, verbosity_level=AGENT_VERBOSITY)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⛏️ Retrieval settings")
    cfg = get_cfg()
    st.caption(f"LLM: `{cfg['model_id']}`")
    k = st.slider("Passages per search after rerank (k)", 3, 7, 6)
    rerank = st.checkbox("Cross-encoder rerank", value=True,
                         help="Control retained for later use; temporarily disabled in code.")
    rerank_pool = st.slider("Rerank pool", 10, 50, 20, disabled=not rerank)
    lang = st.selectbox("Language filter", ["(any)", "ru", "en"], index=0)
    lang = None if lang == "(any)" else lang
    max_steps = st.slider("Agent max steps", 3, 12, 6)
    enhanced = st.checkbox("Academic-exposition prompt", value=True,
                           help="Wrap the question to force multi-query, cited synthesis.")
    st.info("Reranker is temporarily disabled in code; controls are retained for later use.")
    st.divider()
    st.subheader("🔎 Quick retrieval test")
    st.caption("Runs the retriever tool only (no LLM) to preview passages.")
    test_q = st.text_input("test query", "скорость циркуляции католита при электроэкстракции никеля")
    if st.button("Search only"):
        tool = get_tool(k, rerank, rerank_pool, lang)
        with st.spinner("Searching…"):
            t = time.time()
            out = tool.forward(test_q)
        st.caption(f"{time.time()-t:.1f}s")
        st.code(out[:6000])

# ------------------------------------------------------------------ main chat
st.title("Nornickel R&D — Hybrid RAG agent")
st.caption("Dense (FAISS/rubert-tiny) + BM25 + RRF fusion, optional bge-reranker-v2-m3, "
           "over ~2,000 mining & metallurgy documents. Agentic multi-query retrieval + synthesis.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

prompt = st.chat_input("Ask about hydro/pyrometallurgy, flotation, electrowinning, water treatment…")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    agent = get_agent_cached(k, rerank, rerank_pool, lang, max_steps)
    task = ENHANCED_QUERY.format(prompt=prompt) if enhanced else prompt
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reasoning… (see terminal for retrieval requests/context)"):
            t0 = time.time()
            try:
                logger.info("Agent run started (task_chars=%d)", len(task))
                answer = agent.run(task)
                logger.info("Agent run finished in %.2fs", time.time() - t0)
            except Exception as e:
                logger.exception("Agent run failed")
                answer = f"**Error:** {type(e).__name__}: {e}"
        st.markdown(answer)
        st.caption(f"⏱ {time.time()-t0:.0f}s")
        # transparency: show the tool calls / retrieved passages if available
        try:
            steps = getattr(agent, "memory", None)
            obs = []
            if steps:
                for s in steps.steps:
                    o = getattr(s, "observations", None)
                    if o and "Passage" in str(o):
                        obs.append(str(o))
            if obs:
                with st.expander(f"🔍 Retrieved evidence ({len(obs)} search step(s))"):
                    for o in obs:
                        st.text(o[:4000])
        except Exception:
            pass
    st.session_state.history.append({"role": "assistant", "content": answer})
