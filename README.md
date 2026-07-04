# NN-ResearchAgent

Hackathon MVP for agentic research over a Russian/English mining and metallurgy corpus.
It combines dense FAISS retrieval and BM25 with reciprocal-rank fusion, optional
cross-encoder reranking, and a `smolagents` research agent. Both CLI and Streamlit
interfaces share the same retrieval engine and helper functions.

## Repository layout

| Path | Purpose |
|---|---|
| `agent_hybrid_cli.py` | Interactive and one-shot CLI agent |
| `agent_hybrid_streamlit.py` | Streamlit chat application |
| `hybrid_agent_tool.py` | Shared agent, model, credentials, and retrieval tool helpers |
| `query_engine.py` | Filtering, deduplication, reranking, citations, and agent-tool API |
| `neural-embeds/salvage_hybrid.py` | Runtime FAISS + BM25 retriever used by the MVP |
| `scripts/preprocess_faiss.py` | Build embeddings and a FAISS index from chunk JSONL files |
| `scripts/preprocess_bm25.py` | Build a BM25 index from the same chunk JSONL files |
| `Dockerfile` | Streamlit GPU image |
| `Dockerfile.cli` | CLI image |
| `DEPLOYMENT.md` | Data layout and production run instructions |

Large corpora, indexes, model caches, and credentials are intentionally excluded from Git.

## Local setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.docker.txt
export OPENAI_API_KEY='...'
```

The LLM endpoint can be changed with `LLM_API_BASE` and `LLM_MODEL_ID`. The defaults
target an OpenAI-compatible API. Never commit `credential.txt` or `.env`.

## Build retrieval artifacts

Both indexes must be built from the same sorted `chunks_*.jsonl` files so their row IDs
remain aligned. Each chunk needs `text` or `embed_text`; provenance fields are retained.

```bash
python scripts/preprocess_faiss.py \
  --chunks-dir extracted/chunks --output-dir artifacts/faiss

python scripts/preprocess_bm25.py \
  --chunks-dir extracted/chunks --output-dir artifacts/bm25
```

Use `--help` for model, batch-size, device, and BM25 tuning options. The current runtime
also supports the legacy/salvaged artifact layout described in [DEPLOYMENT.md](DEPLOYMENT.md).

## Run

```bash
# One question
python agent_hybrid_cli.py --ask "Как очищают шахтные воды?" --lang ru

# Interactive mode; skip the expensive reranker on CPU
python agent_hybrid_cli.py --no-rerank

# Web UI
streamlit run agent_hybrid_streamlit.py
```

## Docker

```bash
docker build -t nn-research-agent .
docker run --gpus all -p 8501:8501 \
  -e OPENAI_API_KEY \
  -v "$PWD/neural-embeds:/app/neural-embeds:ro" \
  nn-research-agent

docker build -f Dockerfile.cli -t nn-research-agent-cli .
docker run --rm -it -e OPENAI_API_KEY \
  -v "$PWD/neural-embeds:/app/neural-embeds:ro" \
  nn-research-agent-cli --no-rerank
```

For exact artifact placement, resource requirements, and a lean image option, see
[DEPLOYMENT.md](DEPLOYMENT.md).
