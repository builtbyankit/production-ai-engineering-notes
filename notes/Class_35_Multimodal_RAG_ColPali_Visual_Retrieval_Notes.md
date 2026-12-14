# Class 35: Multimodal RAG with ColPali and Visual Document Retrieval

**Date:** 5 December 2026<br>
**Instructor:** Paul<br>
**Recording:** [Watch Class 35](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b14a54c9f85836531e30dcf)<br>
**Duration:** 2 hr 18 min 35 sec<br>
**Scope:** Visual retrieval over document pages, ColPali and late interaction, a GPU-backed indexing/query demonstration, and when this heavier approach is worth its cost.

## Quick Updates

- The class opened the multimodal document-processing module and focused on images in documents; audio was deferred.
- Paul previewed OCR/layout detection as the next step in the module and said later sessions would cover graph and vectorless retrieval.
- The ColPali demonstration depended on a GPU. Colab/Kaggle allocation problems interrupted setup; the class eventually ran a T4/A100-backed workflow.

## Session map

```mermaid
flowchart LR
  PDF[PDF pages] --> IMG[Render each page as an image]
  IMG --> ENC[Vision-language encoder]
  ENC --> MV[Multi-vector page representations]
  MV --> IDX[Vector / late-interaction index]
  Q[Text query] --> RET[Retrieve and rank pages]
  IDX --> RET
  RET --> CTX[Selected page images and metadata]
  CTX --> GEN[Vision-language answer model]
  GEN --> A[Answer with page-level evidence]
```

This is a page-oriented retrieval path: it keeps visual evidence such as charts, tables, and layout in view instead of reducing every page to extracted text before retrieval. It still has to render, encode, store, retrieve, and pass evidence to a model, so “no chunking” does not mean “no processing.”

## Why visual document retrieval?

Text extraction is often enough for prose-heavy documents. It can lose relationships encoded in page layout, tables, diagrams, typography, and infographics. A caption or OCR text can preserve some meaning, but it may omit details that the user later asks about. Paul framed the choice around the source material: use a visual route when visual evidence is central; keep a conventional text RAG pipeline for mostly textual corpora.

He used a rough visual-feature progression—pixels, textures, patterns, object parts, objects, scenes, and video—to explain why a short caption cannot represent every detail in an image. This is an intuition, not a fixed taxonomy of stages shared by all vision models.

## ColPali and late interaction

The class discussed ColPali as a model family that embeds rendered document pages as images and returns multiple visual vectors per page. A late-interaction scorer compares the query representation with the page’s vectors during retrieval. This differs from first extracting text, splitting it into text chunks, and embedding each chunk independently. The original ColPali paper describes this page-image and multi-vector retrieval approach; the model and scoring details are implementation-specific ([ColPali paper](https://arxiv.org/abs/2407.01449)).

The practical implication is that page structure can contribute directly to retrieval. The page number, source, and other identifiers should remain attached as metadata so a retrieved visual result can be traced back to the source. Paul noted that a page-level result may be less fine-grained than a text span: retrieval can identify a relevant page without pinpointing the exact phrase or region.

The instructor contrasted this with a custom multimodal pipeline that separates text, tables, figures, and images into distinct chunks and records each chunk’s modality. That approach offers more control and can preserve precise text spans, but requires parsing, routing, metadata, and chunk relationships. The whole-page approach treats the page as one visual retrieval unit rather than separately classifying its contents.

## GPU-backed indexing and querying

The live notebook used a ColPali/Byaldi-style engine with a PDF rendered page by page. The instructor indexed a research-paper PDF, retrieved top candidates for a text query, and passed a selected page image to a vision-language model to answer questions about a table or figure. He showed that the model could answer a question about a table value and describe a transformer diagram, then encouraged testing with harder questions and different documents.

The demonstration was not a controlled accuracy benchmark. It used a small set of research-paper pages, produced both successful and uncertain retrievals, and depended on a GPU. The instructor estimated that the retrieval/encoding model needs GPU capacity at indexing time and at query time; a continuously available GPU can materially increase operating cost. He had not used this approach in production and presented cost and weaker fine-grained transparency as reasons to evaluate alternatives.

No executable code cell was preserved in the transcript, so this note records the demonstrated workflow rather than reconstructing a code sample from memory.

## When to use it—and what to measure

Use visual page retrieval when the answer depends on figures, charts, tables, or other visual relationships that text extraction would flatten or discard. For text-only documents, a conventional text pipeline is usually simpler. Before selecting a model, compare retrieval quality on representative pages, latency, GPU memory, throughput, hosting needs, language coverage, licensing, and end-to-end cost.

The notebook’s image-based approach removes text-chunk construction from that retrieval path, but it does not eliminate page rendering, embedding, index maintenance, model hosting, source metadata, or answer verification. A small top-K result and page-level provenance help limit the context sent to the answer model. Evaluate failures on dense tables, low-quality scans, multilingual pages, and questions requiring evidence across multiple pages; the class did not demonstrate a validated multi-hop strategy.

## Production RAG and operating considerations

In the closing discussion, Paul recommended collecting user feedback and evaluating samples asynchronously in batches rather than running expensive evaluation on the inference server for every response. A separate evaluation worker or scheduled job can keep evaluation from competing with online inference resources. This is one operating pattern, not a prohibition on real-time checks: lightweight validation and safety controls may still belong on the request path.

For scale, the discussion raised replicas and multi-region database deployments, multi-tenancy, and vector quantization as possible tools. These choices depend on the vector database, workload, consistency needs, and measured memory/latency tradeoffs; the session did not define universal vector-count thresholds.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| How does page-image embedding work, and is the page split into text chunks? | The page image is encoded into visual vectors and retrieved as a page-level unit; the instructor contrasted it with separately chunked text and images. Keep page/source metadata for traceability. |
| What if a page contains both text and images? | The page-oriented path handles the page together; a custom multimodal pipeline can instead split text, tables, and images and label each chunk’s modality. Choose based on the needed granularity and visual content. |
| Is page retrieval as transparent as text retrieval? | Not always. It may identify a useful page without locating the exact supporting span, so preserve page IDs and inspect returned evidence. |
| How should RAG quality be monitored in production? | Capture feedback and examples, then run scheduled or batch evaluations, preferably on separate capacity from online inference. Use task-specific metrics and review failures. |
| How can a large vector system scale? | Consider database replicas and horizontal/multi-region design; quantization may reduce vector storage needs. Validate the impact on recall, latency, and consistency for the chosen database. |
| Should a changing tender/evaluation corpus use keyword search or semantic retrieval? | Exact keyword search is useful when wording is stable; semantic retrieval handles paraphrases better. A hybrid design may fit, and document update frequency affects whether a model-only or retrieval-backed solution is practical. |
| When is a vectorless or graph-based approach useful for financial documents? | The instructor suggested hierarchy-aware methods when reports have tables of contents, page references, or relationships; without such structure, conventional retrieval may be more suitable. |
| Can a cloud model gateway route requests? | Paul said Azure AI Foundry and Amazon Bedrock provide gateway/routing features; compare their current capabilities and constraints with specialized gateways before choosing. |

The final open-floor also covered framework/course preferences, upcoming projects, and career planning. Those personal or promotional discussions did not change the technical content of this class and are not reproduced here.

## What's Next

- The next class was scheduled to compare single-stage and dual-stage OCR/layout-detection pipelines.
- Later sessions were expected to cover graph-based and vectorless document retrieval.

## Key Pointers to Remember

- Visual retrieval can retain page-level evidence that ordinary text extraction may lose.
- ColPali-style retrieval uses visual page representations and late interaction; it is not simply text RAG with a different embedding model.
- Keep source IDs and page metadata even when retrieval returns page images.
- Page-level retrieval may be less precise than span-level retrieval and can require a GPU for both indexing and querying.
- Benchmark visual and text pipelines on the same representative documents, queries, quality targets, and cost assumptions.
- Batch evaluation can protect inference capacity, while online safety and validation remain separate design decisions.

## Action Items After Class 35

- [ ] Try visual retrieval on a document where diagrams or tables carry essential information.
- [ ] Compare returned pages with text-based retrieval and record missed visual evidence.
- [ ] Estimate GPU, storage, and query-time cost before considering a production deployment.
- [ ] Preserve page numbers and source identifiers in the retrieval result.

*Notes compiled from the full Class 35 transcript — “05 Dec Introduction to RAG part 1,” Production AI Engineering, Krish Naik Academy.*
