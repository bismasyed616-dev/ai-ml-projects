# TenderLens — bilingual (RO/EN) question answering over procurement documents

A retrieval-augmented QA pipeline for public-tender documents, built to compare retrieval strategies *with
measurements* on Romanian and English, including cross-lingual questions (English question, Romanian-only document).

> **The corpus is synthetic.** 60 invented tenders (authorities, projects and figures are made up), 30 of them in both
> Romanian and English, 30 in Romanian only → 90 documents, 450 chunks, 630 questions with gold labels. It exists so
> results are reproducible. Numbers below measure the *pipeline on this benchmark*, not real-world accuracy on real
> tenders, which are longer, messier and scanned.

## Pipeline
`documents → chunks (with tender title as context header) → BM25 (diacritic-insensitive) + dense multilingual
embeddings → Reciprocal Rank Fusion → extractive answer (or optional Claude generation with citations)`

- Dense model: `paraphrase-multilingual-MiniLM-L12-v2`, run through `transformers` + PyTorch (mean pooling).
- Romanian handling: diacritics stripped before tokenising, so *"garantia"* and *"garanția"* match.
- Optional: `python -m src.ask "…" --llm` grounds a Claude answer in the retrieved chunks with `[n]` citations
  (needs `ANTHROPIC_API_KEY`; **not** used in the evaluation below).

## Results — chunk retrieval (hit@k = correct chunk in top-k), 210 questions per setting

| Setting | BM25 hit@1 / hit@5 | Dense hit@1 / hit@5 | Hybrid (RRF) hit@1 / hit@5 |
|---|---|---|---|
| RO question → RO doc | 0.42 / **1.00** | 0.27 / 0.66 | 0.36 / 0.91 |
| EN question → EN doc | 0.28 / **1.00** | 0.65 / 0.90 | 0.41 / 0.995 |
| EN question → RO-only doc (cross-lingual) | 0.00 / 0.00 | **0.11 / 0.39** | 0.00 / 0.005 |

End-to-end extractive answer accuracy (top-3 chunks → one sentence containing the gold value), hybrid retrieval:
RO→RO 0.50, EN→EN 0.65, cross-lingual 0.03 (dense retrieval: 0.07).

## What the numbers say (findings, including the unflattering ones)
1. **BM25 is excellent within one language** (hit@5 = 1.0) and useless across languages — no shared words.
2. **Dense embeddings are the only thing that works cross-lingually**, but only partly (hit@5 = 0.39), and this small
   multilingual model is *weaker than BM25 on Romanian* in-language.
3. **Naive hybrid fusion hurt the cross-lingual case** (0.005 hit@5): BM25 still "voted" for wrong documents that share
   a few tokens ("web", "public"), and unweighted RRF let that noise drown the dense signal. Next step: weight the
   fusion or gate BM25 on language detection.
4. **Hit@1 is low everywhere** because every tender yields five chunks that share the same title header, so the
   system finds the right tender but often not the right *field*. A cross-encoder re-ranker is the obvious fix.
5. **Negative result kept on purpose:** a two-stage variant (find the tender by title, then pick the chunk) scored
   *worse* (hit@5 0.57 overall vs 0.64 hybrid). It is still in `retrieve.py` as `mode="two_stage"`.
6. A bug found along the way: the benchmark originally omitted the authority name from non-header chunks, making
   same-project tenders indistinguishable. Fixed by putting the full title in every chunk header.

## Run
```powershell
pip install -r requirements.txt
python -m src.corpus      # regenerate the synthetic corpus (seeded)
python -m src.evaluate    # writes reports/metrics.json
python -m src.ask "Care este termenul limită pentru depunerea ofertelor la Reabilitarea drumului comunal DC12?"
python -m pytest -q
```
