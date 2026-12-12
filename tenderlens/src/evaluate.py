"""Retrieval + answer evaluation on the synthetic benchmark. Run: python -m src.evaluate"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .answer import extractive_answer
from .corpus import load
from .embed import Embedder
from .retrieve import Retriever, make_chunks
from .text import norm_answer

REPORTS = Path(__file__).resolve().parent.parent / "reports"
KS = (1, 3, 5)


def is_relevant(chunk, item):
    return chunk.doc_id == item["doc_id"] and chunk.kind == item["chunk"]


def main():
    REPORTS.mkdir(exist_ok=True)
    docs, qa = load()
    chunks = make_chunks(docs)
    emb = Embedder()
    retr = Retriever(chunks, emb)
    qvecs = emb.encode([q["question"] for q in qa])
    print(len(docs), "docs", len(chunks), "chunks", len(qa), "questions")

    table = {}
    for mode in ("bm25", "dense", "hybrid", "two_stage"):
        per = defaultdict(lambda: {"n": 0, **{f"hit@{k}": 0 for k in KS}, "mrr": 0.0})
        for item, qv in zip(qa, qvecs):
            res = retr.search(item["question"], k=10, mode=mode, qvec=qv)
            rank = next((r + 1 for r, c in enumerate(res) if is_relevant(c, item)), None)
            for key in (item["setting"], "ALL"):
                s = per[key]
                s["n"] += 1
                s["mrr"] += 1 / rank if rank else 0
                for k in KS:
                    s[f"hit@{k}"] += int(rank is not None and rank <= k)
        table[mode] = {key: {m: (v / s["n"] if m != "n" else v) for m, v in s.items()} for key, s in per.items()}
        print(mode, json.dumps(table[mode]["ALL"], indent=None))

    # End-to-end extractive answer accuracy: retrieve top-3 -> pick one sentence -> does it contain the gold value?
    answer_acc = {}
    for mode in ("hybrid", "dense"):
        ok, by_setting = 0, defaultdict(lambda: [0, 0])
        for item, qv in zip(qa, qvecs):
            res = retr.search(item["question"], k=3, mode=mode, qvec=qv)
            ans = extractive_answer(item["question"], res, emb)["answer"]
            hit = any(norm_answer(g) in norm_answer(ans) for g in item["gold"])
            ok += hit
            by_setting[item["setting"]][0] += hit
            by_setting[item["setting"]][1] += 1
        answer_acc[mode] = {"ALL": ok / len(qa), **{k: v[0] / v[1] for k, v in by_setting.items()}}
        print("answer accuracy", mode, answer_acc[mode])

    out = {"corpus": {"documents": len(docs), "chunks": len(chunks), "questions": len(qa), "synthetic": True},
           "retrieval": table, "extractive_answer_accuracy": answer_acc, "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2"}
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
