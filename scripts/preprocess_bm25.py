#!/usr/bin/env python3
"""Build a multilingual BM25s index from chunk JSONL in deterministic row order."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

TOKEN_PATTERN = r"(?u)\b[\w][\w.+-]*\b"


class BilingualStemmer:
    def __init__(self):
        import Stemmer
        self.ru = Stemmer.Stemmer("russian")
        self.en = Stemmer.Stemmer("english")

    def __call__(self, word: str) -> str:
        return (self.ru if re.search("[а-яё]", word, re.I) else self.en).stemWord(word)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-dir", type=Path, default=Path("extracted/chunks"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/bm25"))
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args()

    import bm25s
    from bm25s.tokenization import STOPWORDS_EN, STOPWORDS_RUSSIAN, Tokenizer

    paths = sorted(args.chunks_dir.glob("chunks_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No chunks_*.jsonl files found in {args.chunks_dir}")
    texts, shard_ids, offsets = [], [], []
    for shard_id, path in enumerate(paths):
        with path.open("rb") as handle:
            while line := handle.readline():
                offset = handle.tell() - len(line)
                item = json.loads(line)
                text = item.get("embed_text") or item.get("text")
                if not text:
                    raise ValueError(f"Missing text at byte {offset} in {path}")
                texts.append(text)
                shard_ids.append(shard_id)
                offsets.append(offset)

    tokenizer = Tokenizer(
        splitter=TOKEN_PATTERN,
        stopwords=sorted(set(STOPWORDS_EN) | set(STOPWORDS_RUSSIAN)),
        stemmer=BilingualStemmer(),
    )
    tokens = tokenizer.tokenize(texts, update_vocab=True, return_as="tuple", show_progress=True)
    retriever = bm25s.BM25(method="lucene", k1=args.k1, b=args.b)
    retriever.index(tokens, show_progress=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(args.output_dir)
    tokenizer.save_vocab(args.output_dir)
    tokenizer.save_stopwords(args.output_dir)
    np.save(args.output_dir / "shard_ids.npy", np.asarray(shard_ids, dtype=np.uint16))
    np.save(args.output_dir / "offsets.npy", np.asarray(offsets, dtype=np.uint64))
    metadata = {
        "rows": len(texts), "method": "lucene", "k1": args.k1, "b": args.b,
        "source_shards": [str(path) for path in paths], "shared_key": "row_id",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Built {len(texts):,}-row BM25 index in {args.output_dir}")


if __name__ == "__main__":
    main()
