# Class 32: LlamaIndex - Reranking and RAG Evaluation

**Date:** 22 November 2026<br>
**Instructor:** Paul<br>
**Recording:** [Watch Class 32](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b036e4f677b28541f906865)<br>
**Duration:** 3 hr 43 min 26 sec<br>
**Scope:** Two-stage retrieval with cross-encoder reranking; model/API examples; six RAG evaluation metrics; and production evaluation and monitoring practices.

## Quick Updates

- Covered reranking after initial candidate retrieval and the latency/quality tradeoff.
- Compared cross-encoder and bi-encoder roles and discussed Jina, BGE, Cohere, MiniLM, and LLM-based approaches.
- Introduced six RAGAS-style metrics across retrieval, generation, and end-to-end behavior.
- Closed with production evaluation, data preparation, monitoring, modality routing, and scale considerations.

## Session map

```mermaid
flowchart LR
  Q[Query] --> R[Retriever: dense / sparse / hybrid]
  R --> C[Candidate chunks]
  C --> X[Cross-encoder reranker]
  X --> K[Top relevant context]
  K --> L[Generator]
  L --> A[Answer]
  C --> E[Retrieval evaluation]
  A --> E2[Generation / end-to-end evaluation]
```

Retrieval is typically the broad candidate-generation stage; reranking is a more expensive second stage that reorders a smaller candidate set using the query and each candidate together. Evaluation then asks separate questions about retrieval coverage, ordering, and whether the generated answer is supported and relevant. Neither adding a reranker nor choosing a single metric guarantees answer quality; measure the behavior on a representative dataset.

## Reranking

### Bi-encoder versus cross-encoder

A bi-encoder independently embeds the query and documents, enabling the document vectors to be computed in advance and searched efficiently. A cross-encoder jointly processes a query-document pair (or a candidate list, for listwise methods) and predicts relevance. Joint interaction can produce a better ordering for the candidates it sees, but per-query scoring costs more than vector lookup. A practical design therefore retrieves a manageable top-N set first and reranks that set, instead of applying a cross-encoder to the entire corpus.

Rerank scores are relevance signals for ordering, not calibrated probabilities unless a model explicitly documents such calibration. Keep original document IDs and metadata attached as candidates move through stages. Select the final top-K with a measured latency/context-size tradeoff.

### Models and approaches discussed

The instructor compared an LLM with structured output, Hugging Face cross-encoder models (including MiniLM), Jina reranker v3, BGE rerankers, Cohere’s API, and Qwen-based models. He recommended lighter models and named Jina/BGE from his own experience; treat this as an instructor preference, not a benchmark conclusion. For each candidate, compare relevance quality, latency, throughput, license, language/domain coverage, hosting constraints, and cost on the task’s own data.

The course resource for Jina is its model card. The card identifies `jina-reranker-v3` as a multilingual listwise reranker, based on Qwen3-0.6B, with a 0.6B parameter count and a reported maximum of 64 candidate documents in a 131K-token context. These are vendor-reported specifications and benchmark results, not guarantees of application performance. The current card points new projects toward v3.5, a fact that changes over time; the lesson itself demonstrated v3. Do not silently replace the historical class example with the newer successor.

The model card’s API usage shape is query plus a list of candidate documents, returning relevance scores and original input indices. A local example calls `model.rerank(query, documents, top_n=...)`. The Hugging Face page requires `trust_remote_code=True` for this model; review and pin remote model code before executing in a controlled environment. The API example uses a placeholder key only; no credentials from the live demo are reproduced here.

### What reranking can and cannot fix

The instructor’s example about “capital of France” showed that retrieval can return keyword-overlapping chunks that do not contain the answer. A reranker may demote such chunks if the evidence is clear, but it cannot recover the right answer if the retriever never returned a useful candidate. Poor parsing, chunk boundaries, and metadata can impose a hard ceiling on retrieval quality. Improve the source extraction and chunking before treating reranking as a cure-all.

Reranking after hybrid retrieval is valid: fuse dense and sparse candidates first, then score the union. Remove duplicate chunks and preserve provenance before passing candidates to the reranker. Reranking can increase latency and API/GPU cost; evaluate the gains and define a fallback/timeout policy if used on a critical path.

The class also discussed custom retrievers and contextual compression. LangChain examples shown in the lesson are version-sensitive; use current library documentation before copying an older `BaseRetriever` or “classic” compression API. A custom domain reranker may be useful where current models fail on specialized terminology or language, but it requires suitable labeled pairs/listwise examples, a reliable evaluation set, and maintenance as the corpus changes.

## RAG evaluation: six metrics

The instructor demonstrated manual calculations beside a RAGAS run. The figures below are teaching examples from one small sample, not expected production scores. LLM-as-judge and embedding-based metrics can vary with evaluator model, prompts, version, and data. Pin tool versions and inspect individual examples rather than relying on a single aggregate.

| Metric | Main question | Typical direction | Reference requirement / caveat |
|---|---|---|---|
| Faithfulness | Are response claims supported by the retrieved context? | Higher is usually better | Uses response and retrieved contexts; judge may decompose answer into claims. |
| Response relevancy | Does the response address the user query? | Higher is usually better | The lesson generated hypothetical questions from the answer and compared embeddings; this is not factual correctness. |
| Context precision | Are relevant retrieved items ranked near the top? | Higher is usually better | Relevance labels/judgments are needed; exact formula is metric/version-specific. |
| Context recall | Does retrieved context contain the information needed by the reference answer? | Higher is usually better | Requires a reference answer/claims in the variant used. |
| Context entities recall | Are reference-answer entities present in retrieved context? | Higher is usually better | Entity extraction can vary, and matching alone does not establish factual support. |
| Noise sensitivity | Does irrelevant context lead the system to make incorrect claims? | Lower is better | Sensitive to evaluator definitions and answer/reference setup. |

### 1. Faithfulness

The lesson decomposed a generated response into claims and checked whether context supported them. Its simple example scored 0.5; the RAGAS demonstration also returned 0.5. Interpret faithfulness as support relative to the provided context, not as a guarantee that the context itself is correct or complete. A faithful response can still be wrong if the source corpus is wrong.

### 2. Response relevancy

The instructor generated three possible questions from an answer, embedded those questions and the original user query, and averaged cosine similarity. The illustrative manual score was about 0.88, while the RAGAS run showed about 0.93. This measures topical alignment, not truth, completeness, or user satisfaction. A fluent answer that is on-topic but unsupported can score well here and poorly on faithfulness.

### 3. Context precision

Context precision concerns the ordering and relevance of retrieved chunks: useful chunks should appear early, while irrelevant chunks should not crowd the top ranks. The lecture used an Eiffel Tower example, with a well-ordered list at 1 and a poorer ordering around 0.42. The class’s formula was a pedagogical average-precision sketch; RAGAS metric definitions can vary by implementation/version and whether reference labels or an LLM judge are used. Consult the current metric documentation rather than copying a simplified formula into production evaluation.

### 4. Context recall

Context recall compares information needed by the reference answer with information present in the retrieved contexts. The class example found two of three reference claims and returned approximately 0.67. High recall can coexist with low precision: a large context may contain the answer plus much irrelevant material.

### 5. Context entity recall

This variant extracts named entities from the reference answer and context and measures coverage. The instructor’s example missed a date/entity and produced about 0.67 manually; RAGAS reported 0.25, illustrating how entity extraction and matching decisions can change results. Treat it as a diagnostic for entity-heavy tasks, not a universal proxy for retrieval quality.

### 6. Noise sensitivity

Noise sensitivity asks whether irrelevant retrieved context is associated with incorrect response claims; lower values indicate less susceptibility under the metric’s definition. The lesson example was about 0.33 manually and in RAGAS. Candidate mitigations discussed included better chunking, reranking, metadata filters, relevance thresholds, and query transformation. The instructor favored these over simply shrinking top-K, but this is an empirical tradeoff: too-small K can reduce recall. Evaluate both missed evidence and noise.

### A useful grouping

- **Generation-focused:** faithfulness and response relevancy.
- **Retrieval-focused:** context precision, context recall, and context entity recall.
- **Interaction/end-to-end concern:** noise sensitivity.

These categories are a practical teaching aid, not mutually exclusive system boundaries. Metric input requirements differ by implementation. Build an evaluation set with query, answer, retrieved contexts, and reference data where needed; identify missing labels explicitly rather than filling them with guesses.

## Building a production evaluation loop

The instructor recommended evaluating batches and maintaining feedback/observability rather than treating every online answer as a hand-judged experiment. A useful loop is:

1. Sample representative queries, including common, difficult, multilingual, and out-of-scope cases.
2. Save retrieved candidates, their ranks, the final context, answer, versions, and latency metadata with appropriate privacy controls.
3. Score retrieval and generation separately using multiple metrics and human review on a smaller calibration set.
4. Compare changes against a stable baseline; inspect regressions by query class and document type.
5. Set task-specific thresholds and alert on drift, missing sources, or latency/cost changes.
6. Use user feedback as evidence to prioritize review, not as a direct unfiltered training label.

The instructor’s architecture advice emphasized source classification and parsing, chunk/metadata design, modality-appropriate embeddings, separate handling where data types require it, and a reranking stage. He described investing substantial early effort in parsing heterogeneous enterprise data, and raised the cost of multimodal GPU processing and the possibility of using serverless GPU capacity for intermittent workloads. These are practical experience-based recommendations; profile the actual workload and security constraints before adopting them.

One Q&A concerned very large organization-wide data and whether every item can be evaluated. A practical answer is to use stratified, representative samples and targeted failure sets, then expand coverage where risk or drift warrants it. The lecture did not provide a validated universal sample size. An off-topic query also needs an explicit policy or guardrail; retrieval metrics alone do not establish safe refusal behavior.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| Can a reranker follow hybrid retrieval? | Yes: retrieve/fuse candidates, deduplicate, then rerank while preserving IDs.<br>Rerank only a measured candidate set; account for added latency and cost. |
| What does a reranker receive? | A cross-encoder jointly scores a query and candidate; listwise models can consider multiple candidates together.<br>Architecture details vary by model; Jina v3 is described as listwise. |
| Is response relevancy factual correctness? | No. It tests topical alignment; faithfulness checks grounding in retrieved context.<br>Use multiple metrics and reference/human review where appropriate. |
| Do all metrics require a reference answer? | No; input requirements vary by metric and implementation.<br>Verify the current RAGAS schema/version; some recall/precision variants require references or judgments. |
| Why did manual and RAGAS scores differ? | LLM judging, embedding comparisons, generated questions, and entity extraction vary.<br>Inspect cases and calibrate evaluators instead of assuming scores are interchangeable. |
| How to evaluate very large corpora or off-topic requests? | Use representative stratified samples and separately measure refusal/topic policy behavior.<br>No universal sample size was established in class. |
| What production work matters first? | Parse/classify source data, design chunking and metadata, then choose retrieval/reranking and monitoring.<br>Validate on workload and constraints; recommendations are experience-based. |
| Was the prior class’s manual fusion formal RSF? | No; the instructor clarified it was a simplified manual score combination.<br>Align scores by stable document identity and distinguish that toy from formal RSF. |

### Detailed discussion

### Can the reranker follow a hybrid retriever?

Yes. Retrieve dense and sparse candidates, combine them using a chosen fusion strategy, deduplicate, and rerank the resulting set. Preserve source IDs so reordering does not lose provenance.

### Why use an API versus a local model?

The tradeoff includes latency, throughput, operating cost, data residency, model updates, hardware availability, and operational ownership. No provider is always faster or cheaper. Benchmark with representative query lengths and concurrency; verify retention and privacy terms for hosted services.

### What does a cross-encoder receive?

Typically the query and one candidate document together for scoring. A listwise model may jointly consider multiple candidates. Do not describe these as equivalent architectures: the Jina v3 card specifically describes a listwise approach with query/document interaction in a shared context.

### Can a custom reranker help a niche domain?

Possibly, if current models underperform on that domain and there is enough high-quality labeled relevance data to train or adapt a model. First establish a baseline, check parsing/chunking, and construct a held-out set. A custom model without reliable labels can overfit or make ranking worse.

### Is answer relevancy the same as factual correctness?

No. Relevance assesses whether the answer addresses the query; faithfulness assesses grounding in retrieved evidence. Reference-based correctness is another evaluation dimension. Use complementary metrics and human review for high-impact uses.

### Do all metrics need a reference answer?

No, input requirements differ. The class’s faithfulness and answer-relevancy examples used query/answer/context signals. Context recall and some precision/entity/noise variants use reference material or judged relevance. Confirm the specific metric’s current schema and assumptions.

### What caused differences between manual and RAGAS scores?

The session showed divergence for response relevancy and particularly entity recall. LLM judgment, generated questions, entity extraction, prompts, and library versions can produce different outcomes. That disagreement is a reason to inspect cases and calibrate the evaluator, not to assume one tool is necessarily correct.

### How should huge corpora and off-topic questions be evaluated?

Use a representative, stratified test suite plus risk-based edge cases; evaluate the abstention/topic policy separately from retrieval relevance. The instructor did not give a universal sample size. If a task must reject unrelated questions, measure that behavior directly.

### What production advice came from the closing discussion?

The instructor put ingestion and data understanding first: identify document structures, parse them reliably, define chunking and metadata, and choose embeddings suited to the modality and query mix. If text and multimodal content need different models or indexes, route queries intentionally and account for cost. Add reranking only after retrieval and evaluate quality/latency. Use feedback and batch metrics to detect changes; large-scale vector systems need their own capacity and index tuning. These are recommendations to test in context, not promised outcomes.

### What did the instructor clarify about the previous class’s score fusion?

A student noted that ordering and matching document lists can make manually combined scores misleading. The instructor agreed with the concern and clarified that the previous day’s function was a simplified manual combination, not the formal RSF example. Preserve that distinction when reusing or explaining the earlier notebook.
## What's Next

Continue testing retrieval and reranking together, then use evaluation results to guide chunking, filtering, model, and latency decisions. Apply current library documentation when adapting version-sensitive APIs shown in the session.

## Key Pointers to Remember

- Retrieval finds a candidate set; reranking reorders only candidates it receives.
- A reranker score is a ranking signal, not automatically a calibrated probability.
- Parsing and chunking quality constrain downstream retrieval and reranking quality.
- Faithfulness, response relevancy, context precision/recall, entity recall, and noise sensitivity measure different behaviors.
- LLM-as-judge scores are evaluator-dependent; pin versions, calibrate, and inspect examples.
- Reranking trades extra cost/latency for potentially better ordering. Measure the tradeoff on representative data.

## Action Items After Class 32

- Build a small evaluation set with queries, retrieved contexts, answers, and references where required.
- Benchmark retrieval-only against retrieval-plus-reranking using ranking and answer-quality metrics.
- Review false positives, missed evidence, noisy context, and entity extraction disagreements.
- Record model/library versions, latency, and costs; check current RAGAS, LangChain, and Jina documentation before adapting examples.
- Add stratified production evaluation and feedback review, with separate tests for off-topic/refusal behavior.

## Sources and provenance

- [Course recording transcript] (class recording, 22 November; fully reviewed through the final Q&A and follow-ups).
- [Jina reranker v3 model card](https://huggingface.co/jinaai/jina-reranker-v3) and [technical report](https://arxiv.org/abs/2509.25085). The model card now recommends v3.5 for new projects; this note records the v3 model discussed in class.
- [RAGAS available metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/), plus its linked metric-specific documentation. Metric behavior is version-sensitive.
- [Sentence Transformers Cross-Encoder documentation](https://www.sbert.net/examples/cross_encoder/applications/README.html) for the retrieve-then-rerank pattern.

**Code provenance:** no instructor notebook or code repository was linked for this class. The source resource was the Jina model card, which provides a local usage shape. The notes do not reproduce runnable lesson code or any API credential. Code/API details should be checked against the library version used by the course before execution.
