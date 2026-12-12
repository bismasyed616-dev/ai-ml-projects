from src.corpus import build
from src.retrieve import Retriever, make_chunks, rrf
from src.text import norm_answer, split_sentences, strip_diacritics, tokenize


def test_diacritics_and_tokenize():
    assert strip_diacritics("Termenul pentru depunerea ofertelor, șțăâî") == "Termenul pentru depunerea ofertelor, staai"
    assert tokenize("Garanția ȘI Valoarea") == ["garantia", "si", "valoarea"]


def test_sentence_split():
    assert len(split_sentences("Prima propoziție. A doua propoziție. Third one.")) == 3


def test_rrf_prefers_items_ranked_high_in_both_lists():
    assert rrf([[1, 2, 3], [2, 3, 9]])[0] == 2


def test_corpus_is_deterministic_and_gold_is_in_corpus():
    d1, q1 = build(20, seed=1)
    d2, q2 = build(20, seed=1)
    assert d1 == d2 and q1 == q2
    chunks = {(c.doc_id, c.kind): [] for c in make_chunks(d1)}
    for c in make_chunks(d1):
        chunks[(c.doc_id, c.kind)].append(norm_answer(c.text))
    for item in q1:  # every question's gold value must be recoverable from its gold chunk in some language
        texts = chunks[(item["doc_id"], item["chunk"])]
        assert any(norm_answer(g) in t for g in item["gold"] for t in texts), item


def test_bm25_retrieves_exact_title_without_diacritics():
    docs, _ = build(12, seed=3)
    chunks = make_chunks(docs)
    ro = next(c for c in chunks if c.lang == "ro" and c.kind == "deadline")
    top = Retriever(chunks).search(f"Termenul limită pentru depunerea ofertelor {ro.title}", k=1, mode="bm25")[0]
    assert (top.doc_id, top.kind) == (ro.doc_id, "deadline")
