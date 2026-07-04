#!/usr/bin/env python3
"""
nn-hack retrieval query engine — integration-ready wrapper over the salvaged hybrid
(dense FAISS + BM25s, RRF-fused) retriever, designed to slot into an agentic RAG system.

Adds on top of neural-embeds/salvage_hybrid.HybridRetriever:
  - one-time load, reusable service object (get_engine() singleton)
  - retrieval modes: hybrid | dense | sparse
  - metadata filtering (lang, category, format_class, doc_id, year, tables, quality)
  - document-level dedup / grouping (diverse sources, not N chunks of one file)
  - neighbor/context expansion around a hit (dense_seq adjacency)
  - JSON-serializable Hit dataclass + citation strings
  - agent tool: TOOL_SCHEMA (function-calling spec) + run_tool(args) dispatcher
  - RAG context builder (numbered, citation-tagged passages under a token budget)

Provenance note: the legacy chunker discarded page/section, so citations are
document-level (doc_id / source_path). row_id is the exact dense/sparse fusion key;
dense_chunk_id (<doc_id>__dNNNNNN) is the stable readable chunk id.
"""
from __future__ import annotations
import json, re, sys, time, threading
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

# the legacy (colleague's) chunker did NOT strip markitdown noise; clean at the output
# boundary so an agent's context window never receives base64 image blobs.
_DATAURI = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]*")
_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
def _clean_text(t: str) -> str:
    if not t:
        return ""
    t = _IMG.sub("", _DATAURI.sub("", t))
    return re.sub(r"[ \t]+", " ", t).strip()

_NE = Path(__file__).resolve().parent / "neural-embeds"
sys.path.insert(0, str(_NE))
ARTIFACT_DIR = str(_NE / "salvaged")


@dataclass
class Hit:
    rank: int
    dense_chunk_id: str
    doc_id: Optional[str]
    row_id: int
    source_path: Optional[str]
    filename: Optional[str]
    category: Optional[str]
    lang: Optional[str]
    format_class: Optional[str]
    year_hints: list
    text: str
    rrf_score: float
    dense_rank: Optional[int]
    sparse_rank: Optional[int]
    dense_l2: Optional[float]
    sparse_score: Optional[float]
    found_by: str                       # both | dense | sparse
    table_count: Optional[int] = None
    ocr_used: Optional[bool] = None
    quality_flag: Optional[str] = None
    rerank_score: Optional[float] = None   # cross-encoder score when rerank=True

    def citation(self) -> str:
        loc = self.source_path or self.filename or self.doc_id or "unknown"
        return f"[{self.dense_chunk_id}] {loc}"

    def to_dict(self) -> dict:
        return asdict(self)


def _found_by(r) -> str:
    d, s = r.get("dense_rank"), r.get("sparse_rank")
    return "both" if (d and s) else ("dense" if d else ("sparse" if s else "none"))


class QueryEngine:
    """Thin, agent-friendly facade over the hybrid retriever."""

    def __init__(self, artifact_dir: str = ARTIFACT_DIR, device: Optional[str] = None,
                 retriever=None, reranker_model: str = "BAAI/bge-reranker-v2-m3"):
        t0 = time.perf_counter()
        if retriever is not None:            # reuse an already-loaded HybridRetriever
            self._r = retriever
        else:
            from salvage_hybrid import HybridRetriever
            self._r = HybridRetriever(artifact_dir, device)
        self.load_seconds = round(time.perf_counter() - t0, 1)
        self.rows = self._r.meta.get("rows")
        self.model = self._r.meta.get("model")
        self.reranker_model = reranker_model
        self._device = device
        self._reranker = None               # lazy: only loaded on first rerank=True call

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.reranker_model, max_length=512,
                                          device=self._device)
        return self._reranker

    # ---- core retrieval -------------------------------------------------
    def retrieve(self, query: str, k: int = 10, mode: str = "hybrid",
                 filters: Optional[dict] = None, group_by_doc: bool = False,
                 candidate_k: int = 80, rrf_constant: int = 60,
                 rerank: bool = False, rerank_pool: int = 50) -> list[Hit]:
        """mode: hybrid|dense|sparse. filters: dict (see _match). group_by_doc: best chunk/doc.
        rerank: cross-encoder re-scores the RRF candidate pool and re-orders (retrieve-wide,
        rerank-narrow). rerank_pool: how many candidates the cross-encoder scores."""
        # candidate depth: k≈50 is the empirical recall knee (see RETRIEVAL_QUALITY.md
        # k-sweep); deeper only helps behind a reranker and hurts diversity/latency.
        want = max(rerank_pool, k) if rerank else k
        over = max(candidate_k, want) if (filters or group_by_doc or rerank) else max(want, 50)
        dense_k = over if mode in ("hybrid", "dense") else 0
        sparse_k = over if mode in ("hybrid", "sparse") else 0
        raw = self._r.search(query, dense_k=max(dense_k, 1), sparse_k=max(sparse_k, 1),
                             final_k=max(over, want) * 2, rrf_constant=rrf_constant)
        # enforce single-mode: keep only that channel and re-rank by its own rank
        if mode == "dense":
            raw = sorted((r for r in raw if r.get("dense_rank")), key=lambda r: r["dense_rank"])
        elif mode == "sparse":
            raw = sorted((r for r in raw if r.get("sparse_rank")), key=lambda r: r["sparse_rank"])

        # collect candidates (apply filters + doc-dedup); gather a POOL when reranking
        limit = want
        hits, seen_docs = [], set()
        for r in raw:
            if filters and not _match(r, filters):
                continue
            if group_by_doc:
                key = r.get("doc_id") or r.get("source_path")
                if key in seen_docs:
                    continue
                seen_docs.add(key)
            hits.append(_to_hit(r, len(hits) + 1))
            if len(hits) >= limit:
                break

        if rerank and hits:
            ce = self._get_reranker()
            scores = ce.predict([(query, h.text) for h in hits],
                                convert_to_numpy=True, show_progress_bar=False)
            for h, s in zip(hits, scores):
                h.rerank_score = float(s)
            hits.sort(key=lambda h: h.rerank_score, reverse=True)

        hits = hits[:k]
        for i, h in enumerate(hits, 1):     # final display ranks
            h.rank = i
        return hits

    # ---- context / expansion -------------------------------------------
    def get_chunk(self, row_id: int) -> dict:
        return self._r._document(int(row_id))

    def neighbors(self, row_id: int, window: int = 1) -> list[dict]:
        """Adjacent legacy chunks of the SAME document (dense_seq order) for context."""
        base = self._r._document(int(row_id))
        did, seq = base.get("doc_id"), base.get("dense_seq")
        out = []
        for delta in range(-window, window + 1):
            rid = int(row_id) + delta
            if rid < 0 or rid >= self.rows:
                continue
            doc = self._r._document(rid)
            if doc.get("doc_id") == did and abs((doc.get("dense_seq") or 0) - (seq or 0)) <= window:
                out.append(doc)
        return sorted(out, key=lambda d: d.get("dense_seq") or 0)

    def build_context(self, hits: list[Hit], max_chars: int = 6000) -> str:
        """Numbered, citation-tagged passages for an LLM answer step."""
        parts, used = [], 0
        for i, h in enumerate(hits, 1):
            block = f"[{i}] source: {h.source_path or h.filename} (doc {h.doc_id}, {h.lang})\n{h.text.strip()}\n"
            if used + len(block) > max_chars and parts:
                break
            parts.append(block); used += len(block)
        return "\n".join(parts)

    def close(self):
        self._r.close()


def _to_hit(r: dict, rank: int) -> Hit:
    return Hit(
        rank=rank, dense_chunk_id=r.get("dense_chunk_id"), doc_id=r.get("doc_id"),
        row_id=int(r["row_id"]), source_path=r.get("source_path"), filename=r.get("filename"),
        category=r.get("category"), lang=r.get("lang"), format_class=r.get("format_class"),
        year_hints=r.get("year_hints") or [], text=_clean_text(r.get("text", "")),
        rrf_score=round(float(r.get("rrf_score", 0.0)), 6),
        dense_rank=r.get("dense_rank"), sparse_rank=r.get("sparse_rank"),
        dense_l2=r.get("dense_l2"), sparse_score=r.get("sparse_score"),
        found_by=_found_by(r), table_count=r.get("table_count"),
        ocr_used=r.get("ocr_used"), quality_flag=r.get("quality_flag"),
    )


def _match(r: dict, f: dict) -> bool:
    """Post-retrieval doc-level metadata filter. Supported keys:
       lang, category, format_class (str or list); doc_id (str/list);
       year_min/year_max (vs year_hints); has_table (bool);
       exclude_ocr (bool); exclude_mojibake (bool); min_chars (int)."""
    def _in(val, spec):
        return val in spec if isinstance(spec, (list, tuple, set)) else val == spec
    if "lang" in f and not _in(r.get("lang"), f["lang"]): return False
    if "category" in f and not _in(r.get("category"), f["category"]): return False
    if "format_class" in f and not _in(r.get("format_class"), f["format_class"]): return False
    if "doc_id" in f and not _in(r.get("doc_id"), f["doc_id"]): return False
    yh = r.get("year_hints") or []
    if f.get("year_min") is not None and not any(y >= f["year_min"] for y in yh): return False
    if f.get("year_max") is not None and not any(y <= f["year_max"] for y in yh): return False
    if f.get("has_table") and not (r.get("table_count") or 0) > 0: return False
    if f.get("exclude_ocr") and r.get("ocr_used"): return False
    if f.get("exclude_mojibake") and r.get("mojibake_repaired"): return False
    if f.get("min_chars") and (r.get("n_chars") or 0) < f["min_chars"]: return False
    return True


# ---- singleton for a long-lived agent process --------------------------
_ENGINE = None
_LOCK = threading.Lock()

def get_engine(device: Optional[str] = None) -> QueryEngine:
    global _ENGINE
    if _ENGINE is None:
        with _LOCK:
            if _ENGINE is None:
                _ENGINE = QueryEngine(device=device)
    return _ENGINE


# ---- agent tool interface ----------------------------------------------
TOOL_SCHEMA = {
    "name": "search_corpus",
    "description": (
        "Search the Nornickel R&D corpus (mining & metallurgy: hydro/pyrometallurgy, "
        "flotation, electrowinning, water treatment, geomechanics). Hybrid dense+lexical "
        "retrieval over 2,014 documents. Returns ranked passages with document provenance. "
        "Use filters for language (ru/en), document category, year range, or to require tables."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural-language query, RU or EN."},
            "k": {"type": "integer", "default": 10, "description": "Number of passages (1-30)."},
            "mode": {"type": "string", "enum": ["hybrid", "dense", "sparse"], "default": "hybrid",
                     "description": "hybrid (default); dense=semantic; sparse=exact lexical/terms/numbers."},
            "rerank": {"type": "boolean", "default": False,
                       "description": "Cross-encoder re-ranks the candidate pool for higher precision "
                                      "(slower). Recommended for hard/cross-lingual/ambiguous queries."},
            "lang": {"type": "string", "enum": ["ru", "en"], "description": "Restrict to a language."},
            "category": {"type": "string", "description": "e.g. 'Обзоры', 'Журналы', 'Материалы конференций'."},
            "year_min": {"type": "integer"}, "year_max": {"type": "integer"},
            "has_table": {"type": "boolean", "description": "Only docs containing extracted tables."},
            "group_by_doc": {"type": "boolean", "description": "One best passage per document (diverse sources)."},
        },
        "required": ["query"],
    },
}

def run_tool(args: dict, engine: Optional[QueryEngine] = None) -> dict:
    """Dispatch a TOOL_SCHEMA call -> compact JSON result for an agent."""
    eng = engine or get_engine()
    filters = {}
    for key in ("lang", "category", "year_min", "year_max", "has_table"):
        if args.get(key) is not None:
            filters[key] = args[key]
    hits = eng.retrieve(
        query=args["query"], k=min(int(args.get("k", 10)), 30),
        mode=args.get("mode", "hybrid"), filters=filters or None,
        group_by_doc=bool(args.get("group_by_doc", False)),
        rerank=bool(args.get("rerank", False)),
    )
    return {
        "query": args["query"], "n": len(hits),
        "results": [{
            "rank": h.rank, "doc_id": h.doc_id, "source": h.source_path,
            "lang": h.lang, "found_by": h.found_by, "score": h.rrf_score,
            "rerank_score": h.rerank_score, "citation": h.citation(),
            "snippet": " ".join(h.text.split())[:400],
        } for h in hits],
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="nn-hack hybrid query engine")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    ap.add_argument("--lang"); ap.add_argument("--category")
    ap.add_argument("--year-min", type=int); ap.add_argument("--year-max", type=int)
    ap.add_argument("--has-table", action="store_true")
    ap.add_argument("--group-by-doc", action="store_true")
    ap.add_argument("--rerank", action="store_true", help="cross-encoder rerank (higher precision, slower)")
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    eng = QueryEngine(device=a.device)
    print(f"# loaded {eng.rows:,} rows in {eng.load_seconds}s (model {eng.model})", file=sys.stderr)
    filters = {}
    if a.lang: filters["lang"] = a.lang
    if a.category: filters["category"] = a.category
    if a.year_min: filters["year_min"] = a.year_min
    if a.year_max: filters["year_max"] = a.year_max
    if a.has_table: filters["has_table"] = True
    hits = eng.retrieve(a.query, k=a.k, mode=a.mode, filters=filters or None,
                        group_by_doc=a.group_by_doc, rerank=a.rerank)
    if a.json:
        print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=1))
    else:
        for h in hits:
            rr = f" rr={h.rerank_score:.2f}" if h.rerank_score is not None else ""
            print(f"{h.rank:2}. rrf={h.rrf_score:.4f}{rr} [{h.found_by}] {h.lang} | {h.filename} ({h.doc_id})")
            print(f"    « {' '.join(h.text.split())[:220]} »")
    eng.close()
