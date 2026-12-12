from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .text import tokenize


@dataclass
class Chunk:
    doc_id: int
    lang: str
    kind: str      # general | deadline | eligibility | award | contract
    title: str
    text: str

    @property
    def indexed_text(self) -> str:  # title is prepended so each chunk keeps its tender context
        return f"{self.title}. {self.text}"


def make_chunks(docs):
    return [Chunk(d["doc_id"], d["lang"], kind, d["title"], text) for d in docs for kind, text in d["chunks"].items()]


def rrf(rankings, k: int = 60, weights=None):
    """Reciprocal Rank Fusion over several ranked lists of indices -> fused ranked list."""
    weights = weights or [1.0] * len(rankings)
    score = {}
    for w, ranking in zip(weights, rankings):
        for rank, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + w / (k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


class Retriever:
    def __init__(self, chunks, embedder=None, chunk_vectors=None):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.indexed_text) for c in chunks])
        self.embedder = embedder
        self.text_vecs = embedder.encode([c.text for c in chunks]) if embedder else None  # title-free, for stage 2
        # one entry per tender title (RO and EN titles both point to the same doc_id) for stage 1
        self.titles = sorted({(c.doc_id, c.title) for c in chunks})
        self.title_bm25 = BM25Okapi([tokenize(t) for _, t in self.titles])
        self.title_vecs = embedder.encode([t for _, t in self.titles]) if embedder else None
        self.vecs = chunk_vectors if chunk_vectors is not None else (
            embedder.encode([c.indexed_text for c in chunks]) if embedder else None)

    def bm25_rank(self, q, k):
        scores = self.bm25.get_scores(tokenize(q))
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in order if scores[i] > 0]  # no lexical overlap -> no vote (matters for cross-lingual queries)

    def dense_rank(self, q, k, qvec=None):
        qv = qvec if qvec is not None else self.embedder.encode([q])[0]
        return list(np.argsort(-(self.vecs @ qv), kind="stable")[:k])

    def find_tenders(self, q, qvec, n=3, pool=20):
        """Stage 1: which tender(s) is the question about? Hybrid (BM25 + dense) over tender titles only."""
        sc = self.title_bm25.get_scores(tokenize(q))
        lex = [int(i) for i in np.argsort(-sc, kind="stable")[:pool] if sc[i] > 0]
        dense = list(np.argsort(-(self.title_vecs @ qvec), kind="stable")[:pool])
        out = []
        for i in rrf([lex, dense]):
            if self.titles[i][0] not in out:
                out.append(self.titles[i][0])
        return out[:n]

    def search(self, q, k=5, mode="hybrid", qvec=None, pool=30):
        if mode == "two_stage":
            qv = qvec if qvec is not None else self.embedder.encode([q])[0]
            ranked = []
            for doc_id in self.find_tenders(q, qv):
                idx = [i for i, c in enumerate(self.chunks) if c.doc_id == doc_id]
                idx.sort(key=lambda i: -float(self.text_vecs[i] @ qv))  # Stage 2: best chunk inside that tender
                ranked += idx
            return [self.chunks[i] for i in ranked[:k]]
        if mode == "bm25":
            idx = self.bm25_rank(q, k)
        elif mode == "dense":
            idx = self.dense_rank(q, k, qvec)
        else:
            idx = rrf([self.bm25_rank(q, pool), self.dense_rank(q, pool, qvec)])[:k]
        return [self.chunks[i] for i in idx]
