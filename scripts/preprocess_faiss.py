#!/usr/bin/env python3
"""Build a row-aligned dense FAISS index and provenance file from chunk JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def chunk_paths(root: Path) -> list[Path]:
    paths = sorted(root.glob("chunks_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No chunks_*.jsonl files found in {root}")
    return paths


def records(paths: list[Path]):
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                item = json.loads(line)
                text = item.get("embed_text") or item.get("text")
                if not text:
                    raise ValueError(f"Missing text in {path}:{line_number}")
                yield item, text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-dir", type=Path, default=Path("extracted/chunks"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/faiss"))
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--passage-prefix", default="")
    args = parser.parse_args()

    import faiss
    from sentence_transformers import SentenceTransformer

    paths = chunk_paths(args.chunks_dir)
    rows = list(records(paths))
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = args.max_seq_length
    vectors = model.encode(
        [args.passage_prefix + text for _, text in rows],
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.output_dir / "index.faiss"))

    fields = ("chunk_id", "doc_id", "source_path", "chunk_type", "page", "section", "lang")
    with (args.output_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row_id, (item, _) in enumerate(rows):
            metadata = {field: item.get(field) for field in fields}
            handle.write(json.dumps({"row_id": row_id, **metadata}, ensure_ascii=False) + "\n")
    manifest = {
        "model": args.model,
        "rows": index.ntotal,
        "dimension": index.d,
        "metric": "inner_product",
        "normalized": True,
        "source_shards": [str(path) for path in paths],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Built {index.ntotal:,}-row FAISS index in {args.output_dir}")


if __name__ == "__main__":
    main()
