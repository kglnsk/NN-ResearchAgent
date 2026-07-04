#!/usr/bin/env python3
"""Salvage a legacy LangChain FAISS store into plain FAISS + bm25s hybrid search.

The legacy pickle is read only by `prepare`; the runtime uses JSONL, NumPy, FAISS,
bm25s, and Sentence Transformers. FAISS row ID is the shared dense/sparse key.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger("hybrid_artifacts")

MODEL = "sergeyzh/rubert-tiny-turbo"
TOKEN_PATTERN = r"(?u)\b[\w][\w.+-]*\b"


class _LegacyObject:
    """Minimal state holder for LangChain/Pydantic objects; no LangChain import."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("langchain") or module.startswith("pydantic"):
            return _LegacyObject
        return super().find_class(module, name)


class BilingualStemmer:
    def __init__(self):
        import Stemmer

        self.ru = Stemmer.Stemmer("russian")
        self.en = Stemmer.Stemmer("english")

    def __call__(self, word):
        return (self.ru if re.search("[а-яё]", word, re.I) else self.en).stemWord(word)


def stopwords():
    from bm25s.tokenization import STOPWORDS_EN, STOPWORDS_RUSSIAN

    return sorted(set(STOPWORDS_EN) | set(STOPWORDS_RUSSIAN))


def _document_payload(document):
    state = document.__dict__
    return state.get("__dict__", state)


def _source_path(metadata):
    if not metadata:
        return None
    raw = str(next(iter(metadata))).replace("\\", "/")
    marker = "/extracted/"
    relative = raw.split(marker, 1)[-1] if marker in raw else raw
    if relative.startswith("docs/"):
        relative = relative[5:]
    return relative[:-3] if relative.endswith(".md") else relative


def _manifest_map(path):
    result = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            result[item["source_path"].replace("\\", "/")] = item
    return result


def _year_hints(source_path):
    """Path-derived hints, not asserted publication dates."""
    if not source_path:
        return []
    current_year = 2026
    return sorted({
        int(value) for value in re.findall(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", source_path)
        if 1900 <= int(value) <= current_year
    })


def audit_faiss(index_path, expected_rows):
    import faiss

    started = time.perf_counter()
    index = faiss.read_index(str(index_path))
    sample_ids = sorted({0, index.ntotal // 2, index.ntotal - 1})
    norms = [float(np.linalg.norm(index.reconstruct(i))) for i in sample_ids]
    audit = {
        "type": type(index).__name__,
        "rows": int(index.ntotal),
        "dimension": int(index.d),
        "metric_type": int(index.metric_type),
        "sample_norms": norms,
        "load_seconds": round(time.perf_counter() - started, 3),
        "row_count_matches_docstore": int(index.ntotal) == expected_rows,
        "vectors_are_normalized": all(abs(value - 1.0) < 1e-4 for value in norms),
    }
    if not audit["row_count_matches_docstore"]:
        raise ValueError(f"FAISS has {index.ntotal} rows, docstore has {expected_rows}")
    return audit


def prepare(args):
    started = time.perf_counter()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    print("[salvage] loading legacy pickle (trusted local artifact only)", flush=True)
    with open(args.legacy_pickle, "rb") as handle:
        docstore, row_to_uuid = _LegacyUnpickler(handle).load()
    documents = docstore.__dict__["_dict"]
    rows = len(row_to_uuid)
    if set(row_to_uuid) != set(range(rows)) or len(documents) != rows:
        raise ValueError("Legacy row mapping is incomplete or non-contiguous")

    faiss_audit = audit_faiss(args.faiss_index, rows)
    manifest = _manifest_map(args.manifest)
    canonical_fields = (
        "id", "source_path", "from_archive", "category", "filename", "ext",
        "extraction_method", "format_class", "pages", "char_count", "lang",
        "ocr_used", "table_count", "table_cells", "quality_flag",
        "mojibake_repaired", "error",
    )
    document_metadata = {}
    for source_path, item in manifest.items():
        metadata = {field: item.get(field) for field in canonical_fields}
        metadata["year_hints"] = _year_hints(source_path)
        document_metadata[item["id"]] = metadata
    (output / "document_metadata.json").write_text(
        json.dumps(document_metadata, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    source_counts = Counter()
    for row_id in range(rows):
        payload = _document_payload(documents[row_to_uuid[row_id]])
        source_counts[_source_path(payload.get("metadata"))] += 1
    source_sequence = defaultdict(int)
    offsets = np.empty(rows, dtype=np.uint64)
    matched_docs = 0
    docs_path = output / "documents.jsonl"
    print(f"[salvage] exporting {rows:,} rows", flush=True)
    with open(docs_path, "wb") as handle:
        for row_id in range(rows):
            uuid = row_to_uuid[row_id]
            payload = _document_payload(documents[uuid])
            source_path = _source_path(payload.get("metadata"))
            source_metadata = payload.get("metadata") or {}
            source_ordinal = next(iter(source_metadata.values()), None)
            canonical = manifest.get(source_path)
            doc_id = canonical.get("id") if canonical else None
            matched_docs += canonical is not None
            dense_seq = source_sequence[source_path]
            source_sequence[source_path] += 1
            record = {
                "row_id": row_id,
                "legacy_uuid": uuid,
                "doc_id": doc_id,
                "source_path": source_path,
                "dense_seq": dense_seq,
                "dense_chunks_in_document": source_counts[source_path],
                "legacy_source_ordinal": source_ordinal,
                "chunk_type": "legacy_markdown",
                "page": None,
                "section": None,
                "n_chars": len(payload["page_content"]),
                "text": payload["page_content"],
            }
            offsets[row_id] = handle.tell()
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                + b"\n"
            )
    np.save(output / "offsets.npy", offsets)

    del documents, docstore, row_to_uuid
    gc.collect()

    print("[salvage] loading texts for bm25s", flush=True)
    corpus = []
    with open(docs_path, encoding="utf-8") as handle:
        for line in handle:
            corpus.append(json.loads(line)["text"])

    import bm25s
    from bm25s.tokenization import Tokenizer

    tokenizer = Tokenizer(
        splitter=TOKEN_PATTERN, stopwords=stopwords(), stemmer=BilingualStemmer()
    )
    tokens = tokenizer.tokenize(
        corpus, update_vocab=True, return_as="tuple", length=rows, show_progress=True
    )
    del corpus
    retriever = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    retriever.index(tokens, show_progress=True)
    bm25_dir = output / "bm25"
    retriever.save(bm25_dir)
    tokenizer.save_vocab(bm25_dir)
    tokenizer.save_stopwords(bm25_dir)

    metadata = {
        "model": MODEL,
        "rows": rows,
        "shared_key": "row_id",
        "faiss_index": os.path.relpath(os.path.abspath(args.faiss_index), output),
        "canonical_doc_matches": matched_docs,
        "canonical_doc_match_rate": matched_docs / rows,
        "faiss": faiss_audit,
        "build_seconds": round(time.perf_counter() - started, 3),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


class HybridRetriever:
    def __init__(self, artifact_dir, device=None):
        import bm25s
        import faiss
        import torch
        from bm25s.tokenization import Tokenizer
        from sentence_transformers import SentenceTransformer

        self.root = Path(artifact_dir)
        self.meta = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        faiss_path = Path(self.meta["faiss_index"])
        if not faiss_path.is_absolute():
            faiss_path = self.root / faiss_path
        started = time.perf_counter()
        logger.info("\n%s\nLOADING FAISS SOURCE\npath: %s\n%s",
                    "=" * 80, faiss_path.resolve(), "=" * 80)
        self.faiss = faiss.read_index(str(faiss_path))
        logger.info("FAISS SOURCE LOADED in %.2fs (rows=%d, dimensions=%d)",
                    time.perf_counter() - started, self.faiss.ntotal, self.faiss.d)

        bm25_path = self.root / "bm25"
        started = time.perf_counter()
        logger.info("\n%s\nLOADING BM25 SOURCE\npath: %s\n%s",
                    "=" * 80, bm25_path.resolve(), "=" * 80)
        self.bm25 = bm25s.BM25.load(self.root / "bm25", mmap=True, load_corpus=False)
        logger.info("BM25 SOURCE LOADED in %.2fs (memory-mapped)",
                    time.perf_counter() - started)
        self.tokenizer = Tokenizer(
            splitter=TOKEN_PATTERN, stopwords=[], stemmer=BilingualStemmer()
        )
        self.tokenizer.load_vocab(self.root / "bm25")
        self.tokenizer.load_stopwords(self.root / "bm25")
        self.offsets = np.load(self.root / "offsets.npy", mmap_mode="r")
        self.documents = open(self.root / "documents.jsonl", "rb")
        self.document_metadata = json.loads(
            (self.root / "document_metadata.json").read_text(encoding="utf-8")
        )
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(self.meta["model"], device=device)

    def close(self):
        self.documents.close()

    def _document(self, row_id):
        self.documents.seek(int(self.offsets[row_id]))
        item = json.loads(self.documents.readline())
        canonical = self.document_metadata.get(item.get("doc_id"))
        if canonical:
            item.update(canonical)
        stable_parent = item.get("doc_id") or "legacy"
        item["dense_chunk_id"] = f"{stable_parent}__d{item['dense_seq']:06d}"
        return item

    def search(self, query, dense_k=50, sparse_k=50, final_k=20, rrf_constant=60):
        vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        dense_distances, dense_rows = self.faiss.search(vector, dense_k)
        dense_rank = {
            int(row): rank
            for rank, row in enumerate(dense_rows[0], 1)
            if row >= 0
        }

        query_tokens = self.tokenizer.tokenize(
            [query], update_vocab=False, return_as="string", show_progress=False
        )
        sparse_rows, sparse_scores = self.bm25.retrieve(
            query_tokens, k=sparse_k, show_progress=False, return_as="tuple"
        )
        sparse_rank = {int(row): rank for rank, row in enumerate(sparse_rows[0], 1)}
        sparse_score = {
            int(row): float(score) for row, score in zip(sparse_rows[0], sparse_scores[0])
        }
        dense_distance = {
            int(row): float(distance)
            for row, distance in zip(dense_rows[0], dense_distances[0]) if row >= 0
        }

        fused = {}
        for row, rank in dense_rank.items():
            fused[row] = fused.get(row, 0.0) + 1.0 / (rrf_constant + rank)
        for row, rank in sparse_rank.items():
            fused[row] = fused.get(row, 0.0) + 1.0 / (rrf_constant + rank)

        results = []
        for row_id, score in sorted(fused.items(), key=lambda item: item[1], reverse=True):
            item = self._document(row_id)
            item.update({
                "rrf_score": score,
                "dense_rank": dense_rank.get(row_id),
                "dense_l2": dense_distance.get(row_id),
                "sparse_rank": sparse_rank.get(row_id),
                "sparse_score": sparse_score.get(row_id),
            })
            results.append(item)
            if len(results) == final_k:
                break
        return results


def query(args):
    retriever = HybridRetriever(args.artifact_dir, args.device)
    try:
        for result in retriever.search(
            args.query, args.dense_k, args.sparse_k, args.final_k
        ):
            print(json.dumps(result, ensure_ascii=False))
    finally:
        retriever.close()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--legacy-pickle", default="neural-embeds/faiss_nornikel/faiss_nornikel/index.pkl")
    p.add_argument("--faiss-index", default="neural-embeds/faiss_nornikel/faiss_nornikel/index.faiss")
    p.add_argument("--manifest", default="extracted/manifest.jsonl")
    p.add_argument("--output-dir", default="neural-embeds/salvaged")
    p.set_defaults(func=prepare)
    p = sub.add_parser("query")
    p.add_argument("query")
    p.add_argument("--artifact-dir", default="neural-embeds/salvaged")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--dense-k", type=int, default=50)
    p.add_argument("--sparse-k", type=int, default=50)
    p.add_argument("--final-k", type=int, default=20)
    p.set_defaults(func=query)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
