"""Answer generation. Default is extractive (no API key, fully offline); optional Claude generation with citations."""
import os

import numpy as np

from .retrieve import Chunk
from .text import split_sentences


def extractive_answer(question: str, chunks, embedder, top_chunks: int = 3):
    """Return the single sentence (among the top retrieved chunks) most similar to the question."""
    cands = [(c, s) for c in chunks[:top_chunks] for s in split_sentences(c.text)]
    # The question names the tender (its title); drop that so sentence choice depends on WHAT is asked, not WHICH tender.
    q = question
    for c in chunks[:top_chunks]:
        q = q.replace(c.title, " ")
    vecs = embedder.encode([s for _, s in cands])
    best = int(np.argmax(vecs @ embedder.encode([q])[0]))
    chunk, sentence = cands[best]
    return {"answer": sentence, "source": f"doc {chunk.doc_id} [{chunk.lang}] / {chunk.kind}", "mode": "extractive"}


def llm_answer(question: str, chunks, model: str = "claude-sonnet-5-5"):
    """Grounded generation with citations. Requires ANTHROPIC_API_KEY; not used by the offline evaluation."""
    import anthropic

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("Set ANTHROPIC_API_KEY to use LLM generation")
    ctx = "\n\n".join(f"[{i + 1}] (doc {c.doc_id}, {c.kind}) {c.text}" for i, c in enumerate(chunks))
    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=400,
        system="Answer ONLY from the numbered context. Cite sources like [1]. If the answer is not in the context, say you cannot find it. Answer in the language of the question.",
        messages=[{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}])
    return {"answer": msg.content[0].text, "mode": "llm"}
