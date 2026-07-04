# nn-hack hybrid-RAG Streamlit app — GPU image for MVP deployment.
# The GPU wins are the cross-encoder reranker (~35s CPU -> <1s) and the embedder;
# FAISS flat search stays on CPU (faiss-cpu) which is fine at 1.4M vectors.
#
# Build:  docker build -t nnhack-rag .
# Run:    see DEPLOYMENT.md (mount data + models + pass the API key)
#
# Adjust the CUDA tag to match the GPU host's driver.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# libgomp1 for faiss/OpenMP; build-essential only if a wheel is missing (PyStemmer)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 build-essential curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.docker.txt .
RUN pip install --no-cache-dir -r requirements.docker.txt

# --- application code (small) ---
COPY query_engine.py hybrid_agent_tool.py agent_hybrid_streamlit.py ./
COPY neural-embeds/salvage_hybrid.py ./neural-embeds/salvage_hybrid.py

# --- pre-bake models so the container starts offline & fast (optional; ~2.4 GB) ---
# Comment this out and mount HF_HOME as a volume instead if you prefer a lean image.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sergeyzh/rubert-tiny-turbo'); \
CrossEncoder('BAAI/bge-reranker-v2-m3', max_length=512)"

# Data artifacts (faiss index + salvaged/) are LARGE (~3.5 GB) and are mounted at
# run time into ./neural-embeds/... — see DEPLOYMENT.md. They are intentionally NOT
# copied into the image (kept out via .dockerignore).

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "agent_hybrid_streamlit.py"]
