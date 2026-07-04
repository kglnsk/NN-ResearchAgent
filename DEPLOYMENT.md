# MVP deployment — hybrid-RAG Streamlit app on the GPU machine

The app is `agent_hybrid_streamlit.py` (dense FAISS + BM25 + RRF, cross-encoder rerank,
smolagents agent over an OpenAI-compatible LLM). This describes exactly what to port and
how to run it in Docker with GPU.

## Why GPU
The FAISS flat search runs fine on CPU (~0.5 s). The GPU payoff is the **cross-encoder
reranker**: ~**35 s/query on CPU → <1 s on GPU**. On GPU you can leave `rerank` ON for the
agent (which fires many searches per question); on CPU keep it for one-off high-precision
lookups only. The container auto-selects CUDA when run with `--gpus all`.

## Files to port

### 1. Application code (small — baked into the image)
| File | Purpose |
|---|---|
| `agent_hybrid_streamlit.py` | Streamlit UI |
| `hybrid_agent_tool.py` | smolagents `HybridRetrieverTool` + agent/creds |
| `query_engine.py` | hybrid retrieval + rerank engine |
| `neural-embeds/salvage_hybrid.py` | `HybridRetriever` (FAISS+BM25+RRF) |
| `Dockerfile`, `requirements.docker.txt`, `.dockerignore` | build |

### 2. Data artifacts — **~3.3 GB** (mounted at run time, NOT baked in)
Preserve this exact layout:
```
neural-embeds/
  faiss_nornikel/faiss_nornikel/index.faiss     1.7 GB   dense index (IndexFlatL2, 1,415,892×312)
  salvaged/
    documents.jsonl                             1.2 GB   row-local text+provenance (seeked, not fully loaded)
    bm25/                                        467 MB   bm25s index in exact FAISS row order
    offsets.npy                                  11 MB    O(1) row → byte offset
    document_metadata.json                       1.1 MB   canonical per-doc metadata (already joined)
    metadata.json                                <1 KB    audit/build info + faiss path
```
`salvaged/metadata.json` points at the faiss index via a **relative** path
(`../faiss_nornikel/faiss_nornikel/index.faiss`), so keep `salvaged/` and `faiss_nornikel/`
siblings under `neural-embeds/`.

### 3. Models — **~2.4 GB** (pre-baked by the Dockerfile, or mount an HF cache)
- `sergeyzh/rubert-tiny-turbo` (query embedder) — ~120 MB
- `BAAI/bge-reranker-v2-m3` (reranker) — ~2.2 GB  *(swap to `Alibaba-NLP/gte-multilingual-reranker-base` ~600 MB via `QueryEngine(reranker_model=...)` if you want a smaller image)*

### 4. Secret (do NOT bake in)
- The LLM API key — pass as `-e OPENAI_API_KEY=…` (or mount `credential.txt`). `api_base`
  and `model_id` default to bothub / `deepseek-v4-flash`; override with `LLM_API_BASE`,
  `LLM_MODEL_ID`.

### Do NOT port (not used at runtime)
`neural-embeds/faiss_nornikel/faiss_nornikel/index.pkl` (842 MB legacy pickle — only for
`salvage_hybrid.py prepare`), `neural-embeds/extracted.7z`, `Base.ipynb`, and the entire
`extracted/` corpus (its metadata is already baked into `salvaged/document_metadata.json`).

## Build & run
```bash
# on the GPU host, from the project root (with the data laid out as above)
docker build -t nnhack-rag .

docker run --gpus all -p 8501:8501 \
  -e OPENAI_API_KEY="$(grep -oP "api_key\s*=\s*['\"]\K[^'\"]+" credential.txt)" \
  -v "$(pwd)/neural-embeds/salvaged:/app/neural-embeds/salvaged:ro" \
  -v "$(pwd)/neural-embeds/faiss_nornikel:/app/neural-embeds/faiss_nornikel:ro" \
  nnhack-rag
# open http://<host>:8501
```
Lean-image alternative: comment out the model-baking `RUN` in the Dockerfile and add
`-e HF_HOME=/opt/hf -v hf_cache:/opt/hf` so models download once into a named volume.

## Resource requirements
- **VRAM:** ~2.5–3 GB (reranker + embedder). Any modern GPU (T4/L4/A10/3090…) is plenty.
- **RAM:** ~4–5 GB (1.7 GB FAISS resident; `documents.jsonl` is seeked, not loaded).
- **Disk:** image ≈ 2–3 GB (code+deps) + ~2.4 GB baked models; data volume ~3.3 GB.
- **Startup:** ~30–90 s (loading the 1.7 GB flat index; faster off local SSD than the current mounted FS).

## Scaling note (post-MVP)
`IndexFlatL2` is brute-force (fine at 1.4 M). Beyond that, or to cut the 1.7 GB RAM and
startup, rebuild as an IVF/HNSW index — and, per `RETRIEVAL_QUALITY.md`, re-embed the
authoritative `extracted/chunks` with a multilingual model (BGE-M3) to close the
cross-lingual gap. The app/tool code is unchanged; only the artifacts swap.
