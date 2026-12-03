## Literature Retrieval — Experimental Hypotheses

**H1:** Dense semantic retrieval achieves higher mean nDCG@10 than lexical retrieval for research-oriented queries.

**H2:** Domain-specific scientific embeddings (SPECTER2) achieve higher mean nDCG@10 than general-purpose embeddings (MiniLM).

**H3:** Hybrid retrieval using Reciprocal Rank Fusion improves retrieval effectiveness by combining complementary lexical and semantic signals.

**H4:** Missing abstracts negatively affect retrieval effectiveness compared with documents containing both titles and abstracts.

### Evaluation Protocol

- Fixed document collection: 148 OpenAlex records.
- Fixed query set: six research-oriented queries.
- Relevance labels: ordinal scale from 0 to 3.
- Primary metric: mean nDCG@10.
- Secondary metrics: Precision@5, Precision@10, MRR, and pooled Recall@10.
- Model parameters must be fixed before final evaluation.
- Relevance assessment should be performed without displaying model names, ranks, or similarity scores.

All hypotheses remain unverified until relevance judgments and experimental evaluation are completed. H4 requires a paired experiment comparing title-only and title-plus-abstract representations for the same documents.