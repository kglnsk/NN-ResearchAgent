"""
Shared building blocks for the nn-hack RAG agents (CLI + Streamlit).

Wraps the hybrid dense+BM25+RRF retriever (with optional cross-encoder rerank) from
query_engine.py as a smolagents `Tool`, plus credential loading and agent construction.
"""
import os
import re
import logging
import time
from pathlib import Path

from smolagents import Tool, LiteLLMModel, CodeAgent

from query_engine import get_engine

_HERE = Path(__file__).resolve().parent
logger = logging.getLogger("hybrid_retriever")


# --------------------------------------------------------------------------- creds
def load_credentials(path: str = None) -> dict:
    """Parse api_key / api_base / model_id from credential.txt (a LiteLLMModel snippet),
    with environment-variable overrides. Never hard-code the key in source."""
    cfg = {
        "model_id": os.environ.get("LLM_MODEL_ID", "openai/deepseek-v4-flash"),
        "api_key": os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY"),
        "api_base": os.environ.get("LLM_API_BASE", "https://bothub.chat/api/v1/openai/v1"),
    }
    cred = Path(path) if path else _HERE / "credential.txt"
    if cred.exists():
        text = cred.read_text(encoding="utf-8", errors="replace")
        for key, pat in (("model_id", r"model_id\s*=\s*['\"]([^'\"]+)['\"]"),
                         ("api_key", r"api_key\s*=\s*['\"]([^'\"]+)['\"]"),
                         ("api_base", r"api_base\s*=\s*['\"]([^'\"]+)['\"]")):
            m = re.search(pat, text)
            if m and not (key == "api_key" and cfg["api_key"]):
                cfg[key] = m.group(1)
    if not cfg["api_key"]:
        raise RuntimeError("No API key found (credential.txt or OPENAI_API_KEY).")
    return cfg


# --------------------------------------------------------------------------- tool
class HybridRetrieverTool(Tool):
    name = "retriever"
    description = (
        "Semantic + lexical hybrid search over the Nornickel R&D corpus (mining & "
        "metallurgy: hydro/pyrometallurgy, flotation, electrowinning, water treatment, "
        "geomechanics; ~2,000 Russian and English documents). Returns the most relevant "
        "passages with their source filename and a citation id. Issue focused, affirmative "
        "queries (not questions); Russian or English both work. Call it multiple times with "
        "different sub-queries to cover a topic thoroughly."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Search phrase, affirmative form, semantically close to the target "
                           "passages. RU or EN. e.g. 'скорость циркуляции католита при электроэкстракции никеля'.",
        }
    }
    output_type = "string"

    def __init__(self, k: int = 6, rerank: bool = True, rerank_pool: int = 30,
                 group_by_doc: bool = True, lang: str = None, device: str = None, **kwargs):
        super().__init__(**kwargs)
        self.engine = get_engine(device=device)     # loads the 1.77 GB index once (singleton)
        # keep the post-rerank top-k small (5-7) so each agent step gets a focused,
        # manageable set of passages rather than a wall of text
        self.k = max(1, min(int(k), 7))
        self.rerank = rerank
        self.rerank_pool = rerank_pool
        self.group_by_doc = group_by_doc
        self.lang = lang

    def forward(self, query: str) -> str:
        assert isinstance(query, str), "query must be a string"
        started = time.perf_counter()
        logger.info("\n%s\nRETRIEVER REQUEST\nquery: %s\n%s",
                    "=" * 80, query, "=" * 80)
        filters = {"lang": self.lang} if self.lang else None
        hits = self.engine.retrieve(
            query, k=self.k, mode="hybrid", filters=filters,
            group_by_doc=self.group_by_doc, rerank=self.rerank, rerank_pool=self.rerank_pool,
        )
        if not hits:
            logger.info("RETRIEVER RESPONSE: no passages (%.2fs)",
                        time.perf_counter() - started)
            return f"No passages found for query: {query!r}"
        out = [f"Retrieved {len(hits)} passages for: {query!r}"]
        for i, h in enumerate(hits, 1):
            conf = f", rerank={h.rerank_score:.2f}" if h.rerank_score is not None else ""
            out.append(
                f"\n===== Passage {i} =====\n"
                f"Source: {h.source_path or h.filename}  (doc {h.doc_id}, {h.lang}, "
                f"found_by={h.found_by}{conf})\n"
                f"Citation: {h.citation()}\n"
                f"{h.text.strip()}"
            )
        response = "\n".join(out)
        logger.info("\n%s\nRETRIEVER RESPONSE (%.2fs, %d passages)\n%s\n%s",
                    "-" * 80, time.perf_counter() - started, len(hits),
                    response, "-" * 80)
        return response


# --------------------------------------------------------------------------- agent
def build_model(cfg: dict = None, requests_per_minute: int = 60) -> LiteLLMModel:
    cfg = cfg or load_credentials()
    return LiteLLMModel(
        model_id=cfg["model_id"], api_key=cfg["api_key"], api_base=cfg["api_base"],
        requests_per_minute=requests_per_minute,
    )


def build_agent(k: int = 8, rerank: bool = True, rerank_pool: int = 30,
                lang: str = None, device: str = None, max_steps: int = 10,
                verbosity_level: int = 10, cfg: dict = None) -> CodeAgent:
    tool = HybridRetrieverTool(k=k, rerank=rerank, rerank_pool=rerank_pool,
                               lang=lang, device=device)
    return CodeAgent(tools=[tool], model=build_model(cfg),
                     max_steps=max_steps, verbosity_level=verbosity_level)


ENHANCED_QUERY = """Provide a comprehensive, well-sourced answer to the following question, in the question's original language: {prompt}

Method:
- Use the `retriever` tool with focused sub-queries (decompose the problem; try both Russian and English phrasings, synonyms, and specific process/material/condition terms).
- Ground every key claim in retrieved passages and cite the source filename and a short excerpt.
- Contrast and reconcile sources; highlight agreements, differences, and gaps.

IMPORTANT — budget your steps: run about 5-8 searches total, then STOP searching and call
`final_answer(...)` with the complete written answer. Do not keep searching until you run
out of steps — always finish by producing the synthesized final answer.

DO NOT LIMIT THE RETRIEVER OUTPUT BY CROPPING IT!

Structure the final answer as:
- A short introduction establishing context and scope.
- A coherent, logically structured exposition with specific in-text references (filename + excerpt).
- A synthesis that ties the findings together.
- A references list (filenames used).

Avoid: single-word bullet lists, superficial overviews, machine translation of the sources.
"""
