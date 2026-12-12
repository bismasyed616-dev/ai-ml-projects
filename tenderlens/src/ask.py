"""CLI: python -m src.ask "Care este termenul limită pentru ...?" [--llm]"""
import argparse

from .answer import extractive_answer, llm_answer
from .corpus import load
from .embed import Embedder
from .retrieve import Retriever, make_chunks

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--llm", action="store_true", help="generate with Claude (needs ANTHROPIC_API_KEY)")
args = ap.parse_args()
docs, _ = load()
emb = Embedder()
hits = Retriever(make_chunks(docs), emb).search(args.question, k=args.k)
for i, c in enumerate(hits, 1):
    print(f"[{i}] doc {c.doc_id} ({c.lang}/{c.kind}): {c.text[:110]}...")
r = llm_answer(args.question, hits) if args.llm else extractive_answer(args.question, hits, emb)
print("\nANSWER:", r["answer"], "|", r.get("source", ""))
