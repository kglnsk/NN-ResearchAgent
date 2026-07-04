#!/usr/bin/env python3
"""
CLI RAG agent over the nn-hack corpus using the hybrid (dense + BM25 + RRF, optional
cross-encoder rerank) retriever. Mirrors agent_wrapper.py but swaps the simple FAISS/FRIDA
tool for the production hybrid retriever in query_engine.py.

  python agent_hybrid_cli.py                      # interactive, hybrid + rerank
  python agent_hybrid_cli.py --no-rerank          # faster (rerank is slow on CPU)
  python agent_hybrid_cli.py --ask "..." --lang ru
"""
import argparse
import sys

from hybrid_agent_tool import build_agent, load_credentials, ENHANCED_QUERY


def main():
    ap = argparse.ArgumentParser(description="Hybrid-RAG agent (CLI)")
    ap.add_argument("--ask", help="single question, then exit (non-interactive)")
    ap.add_argument("--k", type=int, default=6, help="passages returned per search after rerank (5-7)")
    ap.add_argument("--no-rerank", action="store_true",
                    help="disable cross-encoder rerank (much faster on CPU)")
    ap.add_argument("--rerank-pool", type=int, default=30)
    ap.add_argument("--lang", choices=["ru", "en"], help="restrict retrieval to a language")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--verbosity", type=int, default=2)
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--raw", action="store_true",
                    help="send the question as-is (skip the academic-exposition wrapper)")
    args = ap.parse_args()

    cfg = load_credentials()
    print(f"Model: {cfg['model_id']} @ {cfg['api_base']}")
    print("Loading hybrid retriever (dense FAISS + BM25 + rerank) — one-time index load…",
          flush=True)
    agent = build_agent(k=args.k, rerank=not args.no_rerank, rerank_pool=args.rerank_pool,
                        lang=args.lang, device=args.device, max_steps=args.max_steps,
                        verbosity_level=args.verbosity, cfg=cfg)
    print(f"✅ Ready (rerank={'off' if args.no_rerank else 'on'}"
          f"{', lang='+args.lang if args.lang else ''}).", flush=True)

    def answer(prompt: str):
        q = prompt if args.raw else ENHANCED_QUERY.format(prompt=prompt)
        print("\nGenerating response…\n", flush=True)
        resp = agent.run(q)
        print("\n" + "=" * 80 + "\nRESPONSE:\n" + "=" * 80)
        print(resp)
        print("=" * 80 + "\n")

    if args.ask:
        answer(args.ask)
        return

    print("Ask questions about the Nornickel R&D corpus. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            prompt = input("\nQuestion: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting…")
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        if not prompt.strip():
            continue
        try:
            answer(prompt)
        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
