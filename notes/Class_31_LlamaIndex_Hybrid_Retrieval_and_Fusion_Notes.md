# Class 31: LlamaIndex - Hybrid Retrieval and Fusion

**Date:** 21 November 2026<br>
**Instructor:** Paul<br>
**Recording:** [Watch Class 31](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b02011b64ddf0dddcb44884)<br>
**Duration:** 3 hr 22 min 02 sec<br>
**Scope:** LlamaIndex vector-store integrations and retrieval, followed by dense/sparse hybrid search, Reciprocal Rank Fusion (RRF), and Relative Score Fusion (RSF). Reranking and RAG evaluation were deferred to the next session.

## Quick Updates

- Completed the LlamaIndex vector-store and retrieval notebook discussion.
- Compared dense semantic retrieval with sparse lexical retrieval.
- Distinguished a manual normalized-score toy from formal RRF and RSF.
- Deferred reranking and RAG evaluation to the next session.

## Session map

```mermaid
flowchart TD
  Q[User query] --> D[Dense semantic retrieval]
  Q --> S[Sparse lexical retrieval: BM25 / TF-IDF]
  D --> F{Fusion}
  S --> F
  F --> R[Ranked candidate chunks]
  R --> G[Answer generation]
```

The session moves from the mechanics of using LlamaIndex with vector stores to the question of how to combine retrievers that produce different kinds of evidence. Dense retrieval captures semantic similarity; sparse retrieval catches lexical matches and terminology. Fusion combines their ranked candidates or scores. A later reranker can improve the ordering of the fused candidates, but the class did not implement that step or RAGAS evaluation.

## LlamaIndex building blocks

The instructor revisited a notebook using a PDF corpus and a query engine. The general flow is: parse documents, split into nodes/chunks, embed and index them, create a retriever or query engine, then synthesize an answer from retrieved context. The examples discussed LlamaIndex defaults and integrations with Chroma, Qdrant, Milvus, Weaviate, and LanceDB. Provider-specific persistence and hybrid-search capabilities differ; an integration wrapper is not necessarily equivalent to the vector database’s native API.

An index may be persisted and restored through LlamaIndex storage abstractions. In the examples, a `StorageContext` holds storage components and `load_index_from_storage` restores an index from its persisted representation. The embedding model and vector dimensionality must remain compatible with the stored vectors. The session mentioned OpenAI `text-embedding-3-small` (1536 dimensions in the demonstrated configuration), `all-MiniLM-L6-v2`, and BGE-M3 as examples, not as a universal model recommendation.

LlamaIndex’s global `Settings` can hold defaults such as the embedding model, avoiding repeated configuration at each call site. This is convenient in a notebook, but explicit per-index configuration can make production behavior easier to inspect and test. An auto-retriever can use an LLM to infer metadata filters from the natural-language query. That may reduce manual filter construction, but it adds model latency and cost and should be evaluated against a simpler, explicit filter.

## Dense and sparse retrieval

### Dense retrieval

The query and each chunk are represented as vectors. Similarity search retrieves candidates whose embeddings are close under the configured metric. Dense search can retrieve semantically related text even when it does not repeat the query’s exact words. Its weaknesses include poor handling of identifiers, rare names, exact phrases, or other lexical details, depending on corpus and embedding model.

### Sparse retrieval

BM25 and TF-IDF are lexical methods: token overlap and term statistics influence a document’s score. Sparse search is useful when exact terms matter but may miss a paraphrase. The instructor demonstrated sparse and dense retrieval over a climate-change document, then compared their outputs. Neither method is guaranteed to win for every query class.

### Combining them

The notebook discussion included two distinct fusion ideas that should not be conflated:

1. **The manual score-combination toy:** normalize dense and sparse scores (the example used min-max normalization) and calculate a weighted score. Conceptually, for document `d`,

   `combined(d) = α × normalized_dense(d) + (1 − α) × normalized_sparse(d)`.

   Then sort by the combined value. The class discussion surfaced an important implementation trap: the two retrievers can return different orders and may not return the same candidate set. Scores must be joined by stable document identity, with missing values handled deliberately. The student raised this alignment issue; the instructor acknowledged it and clarified that the earlier manual function was only a toy score fusion, not the formal RSF example. Do not present that code as a complete, production-safe fusion implementation.

2. **Formal Reciprocal Rank Fusion (RRF):** combine ranks rather than raw scores. A common form is `RRF(d) = Σᵢ wᵢ / (k + rankᵢ(d))`, where each retriever contributes according to the document’s rank, `wᵢ` is an optional retriever weight, and `k` is a smoothing constant often set to 60. A document absent from one result list receives no contribution from that list. Since RRF uses ranks, it avoids directly comparing incompatible dense and sparse score scales.

3. **Relative Score Fusion (RSF):** normalize each retriever’s scores onto a comparable relative scale, then combine the normalized values with weights. The demonstrated explanation used min-max normalization. RSF retains information about score gaps, so its output depends on the score distribution and normalization choices; unlike RRF, it is not rank-only.

The instructor’s preference for giving dense search greater weight was an example heuristic, not a general rule. Tune weights and candidate depths against a representative query set and a ranking metric. The right approach depends on whether the application needs exact-term recall, semantic paraphrase handling, or both.

## Practical decisions and cautions

- Collections, indexes, and partitions should follow access, lifecycle, and retrieval needs. Do not create a new collection for every small corpus fragment merely because the vector count is growing.
- Keep embedding dimensions and embedding spaces consistent within an index. Changing embedding models generally requires a separately indexed corpus or a deliberate re-embedding/migration.
- Attach useful metadata at ingestion so the retriever can filter on document type, tenant, date, or other meaningful attributes. A metadata filter is not by itself an authorization system; verify the database and application’s access-control guarantees.
- For continually updated corpora, define an ingestion and versioning process. The instructor’s suggestion to stage data in a separate collection before swapping it into service is one possible deployment pattern, not a universal requirement.
- Query rewriting is a separate transformation step; it is not automatically implied by a query engine. Short or ambiguous questions may need clarification, rewriting, or query expansion, and these paths should be evaluated.
- An LLM-based auto-retriever can generate metadata filters but should not be assumed to solve scale, authorization, or retrieval-quality problems.
- The instructor’s comparisons of vector database products and recommendations (including preferences for Qdrant, Milvus, Weaviate, LanceDB, and Chroma) are experience-based opinions. Product capabilities, costs, and security features vary by version and deployment.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| How do dense and sparse retrieval differ? | Dense search matches semantic vectors; sparse BM25/TF-IDF uses lexical signals. Combining them can help across query types.<br>Evaluate by query class; neither method wins universally. |
| How do RRF and RSF differ? | RRF combines reciprocal ranks; RSF normalizes and combines scores.<br>Score normalization and candidate alignment need care in RSF/manual fusion. |
| Must retriever lists have the same order? | No; combine by stable document identity rather than list position.<br>Define handling for missing candidates and duplicate chunks. |
| Does LlamaIndex automatically rewrite queries or infer filters? | These are optional components; auto-retrieval can infer metadata filters.<br>LLM-driven filtering adds cost/latency and is not an authorization mechanism. |
| How should collections, dimensions, and access be handled? | Organize indexes by lifecycle, metadata, isolation, and access patterns; keep vector spaces compatible.<br>Product ACL and DB guarantees vary; verify the selected deployment. |
| What about OCR languages and provider recommendations? | The instructor requested sample files before advising on multilingual OCR.<br>Vendor comparisons were experience-based, not benchmark findings. |

### Detailed discussion

### What is the difference between dense and sparse search?

Dense retrieval compares semantic vector representations. Sparse retrieval relies on token-level lexical signals such as BM25 or TF-IDF. Dense retrieval may match paraphrases; sparse retrieval may preserve exact-term matches. A hybrid approach can combine their strengths, provided the fusion implementation and evaluation are sound.

### How do RRF and RSF differ?

RRF accumulates reciprocal rank contributions; it does not need the retrievers’ raw scores to share a scale. RSF normalizes relative scores and combines those values, so score calibration/distribution matters. The instructor worked through a small ranked-list calculation for RRF and weighted examples. A higher weight gives one retriever a larger contribution.

### Do the two retrieval lists need matching order?

No. Their rankings are independent. But manual score fusion must align items by document identity, not by list position. If one list omits a candidate, the implementation needs a defined missing-score policy. This was raised during the lecture and remains a useful code-review check.

### Does LlamaIndex always generate filters or rewrite a query?

No. The auto-retriever can ask an LLM to derive metadata filters, but it is an optional component with cost and latency. Query transformation is also a separate feature that must be configured where needed.

### How should indexes and collections be organized?

Organize around data lifecycle, metadata, isolation, and access patterns. Avoid treating collection count as a direct substitute for sharding or database sizing. If a single collection mixes incompatible vector dimensions or model spaces, similarity comparisons become invalid; separate indexes or re-embed consistently.

### What about duplicate data, ACLs, and enterprise access?

Use stable document IDs, source/version metadata, and idempotent ingestion to detect duplicates and updates. Access control must be designed in the application and verified against the selected provider/deployment. The instructor made broad comments about what vector stores do or do not provide; those are not portable claims across products.

### Which OCR languages or vector DB are best?

The instructor discussed multilingual OCR needs and asked for sample documents before making a more specific assessment. The session did not establish a comparative benchmark. Vendor and product recommendations were instructor opinion, not a measured result in this lecture.

### What was postponed?

Reranking and retrieval/generation evaluation were reserved for the next class. The Q&A also touched on observability and project sequencing, but did not add implementation material to this notebook.
## What's Next

The next class was planned to cover reranking and RAG evaluation. Those topics were not completed in this session.

## Key Pointers to Remember

- RRF is rank-based; RSF uses normalized scores. Do not use the terms interchangeably.
- The manually weighted score example was a toy demonstration, not the formal RSF implementation.
- Join dense and sparse candidates using document identity, never list position.
- Keep embedding dimensions/models compatible within an index and treat ACLs as an application/deployment design requirement.
- Tune fusion and retriever weights against representative queries; the instructor’s dense-heavy weighting was a heuristic.

## Action Items After Class 31

- Re-run dense-only, sparse-only, and hybrid retrieval on a representative query set.
- Inspect candidate overlap and document identity handling in any score-fusion implementation.
- Compare RRF and RSF with an agreed ranking metric before choosing weights.
- Check the selected vector store’s current persistence, filtering, and access-control documentation.

## Resource note

The supplied 21-page PDF at the provided course resource URL is **Gao et al., “Retrieval-Augmented Generation for Large Language Models: A Survey,” arXiv:2312.10997v5 (27 March 2024)**. It is a survey, not the Self-RAG paper. Its figures show the standard indexing → retrieval → generation pipeline and the paper’s naive/advanced/modular RAG taxonomy. The survey discusses hybrid retrieval, reranking, query optimization, and evaluation as areas in the broader RAG design space; it is background reading rather than a worked source for the session’s LlamaIndex code. The primary Self-RAG paper is Asai et al., arXiv:2310.11511.

## Sources

- [Course recording transcript] (class recording, 21 November; fully reviewed through closing Q&A).
- [Supplied RAG survey PDF](https://arxiv.org/abs/2312.10997), Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey*, v5.
- [Self-RAG primary paper](https://arxiv.org/abs/2310.11511), Asai et al. (mentioned in class; distinct from the supplied PDF).
- [LlamaIndex documentation](https://docs.llamaindex.ai/).

**Code provenance:** no class-specific instructor notebook or code repository was available with the supplied materials. The score equation above is a compact restatement of the instructor’s demonstrated method, not copied runnable code. No API keys or transcript excerpts are included.
