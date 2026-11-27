# Class 30: LlamaIndex Foundations, Chunking, and Retrieval

**Date:** 15 November 2026<br>
**Recording:** [Watch LlamaIndex](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6afa1105af46f5f3df295f13)<br>
**Instructor:** Krish Naik<br>
**Duration:** 3 hr 17 min 10 sec
## Session summary

This session introduced LlamaIndex as a framework for preparing external data for LLM applications and retrieving relevant context at query time. The class moved through the document-to-node-to-index flow, global defaults, vector indexing, query engines, chunking, metadata, relationships, and ingestion pipelines. It used small sample documents and a PDF example. Persistent vector stores and more advanced retrieval were left for later sessions.

The high-level pipeline is:

```text
Source data → Documents → Nodes (chunks + metadata) → Index/retriever
                                                Query → retrieved nodes
                                                retrieved context → response synthesis
```

The stages are separable. Ingestion prepares and indexes content; a retriever selects candidate nodes for a query; a response synthesizer or query engine can then use an LLM to produce an answer. A direct retriever call does not itself require generation.

## Quick Updates

- LlamaIndex was introduced through the Document → Node → Index → Retrieval → Response flow.
- The live class covered settings, basic vector indexing/querying, document loading, chunking, metadata, node relationships, and ingestion pipelines.
- Retrieval and response synthesis are separable; direct retrieval does not generate an answer.
- Persistence, hybrid retrieval, reranking, evaluation, and multimodal extraction were deferred or supplementary.

## What's Next

The instructor said persistent storage and more retrieval approaches would follow. Hybrid search, reranking, and later evaluation/multimodal material were on the roadmap. The supplementary evaluation notebook is an exercise outline, not completed class results; no chunk-size winner or measured score was established here.

## LlamaIndex concepts

### Documents, nodes, and indexes

A `Document` is a source-level container with text and metadata. A `Node` is a smaller unit derived from a document, commonly a chunk used for embedding and retrieval. Nodes can retain source metadata and relationships. An index organizes nodes for a retrieval or query strategy.

The class compared these ideas to familiar LangChain abstractions: a data loader corresponds broadly to a LlamaIndex reader, text chunks to nodes, and a retriever/query engine to retrieval and answer construction. The mapping is conceptual, not a one-to-one API equivalence.

`VectorStoreIndex.from_documents(...)` can take documents through node parsing, embedding, and indexing using configured defaults. In the starter example, the default vector store is in-memory, which is useful for a demonstration but does not survive process termination unless persistence or an external vector database is configured.

### Settings

The class demonstrated the `Settings` object for default LLM, embedding model, node parser, and chunk settings. This centralizes defaults; individual components can still receive explicit settings. The starter notebook contains an example configuration:

```python
Settings.llm = OpenAI(model="gpt-5-nano", temperature=0.1)
Settings.embed_model = OpenAIEmbedding(
    model="text-embedding-3-small",
    dimensions=1536,
)
Settings.chunk_size = 1024
Settings.chunk_overlap = 200
Settings.node_parser = SentenceSplitter(
    chunk_size=Settings.chunk_size,
    chunk_overlap=Settings.chunk_overlap,
)
```

The notebook was refreshed after the live session. Its top-level prose contains later model/version commentary, while this code and the transcript identify the class-time model as `gpt-5-nano`. Avoid copying later notebook commentary as if it were said in class. API keys are read from environment variables; the notebook explicitly warns against printing keys. Never place credentials in notes.

## Build a small index and query it

The notebook creates three small `Document` objects with content and fields such as `source` and `category`, then builds a `VectorStoreIndex`. The query-engine pattern from the supplied notebook is:

```python
index = VectorStoreIndex.from_documents(documents, show_progress=True)

query_engine = index.as_query_engine(
    similarity_top_k=2,
    response_mode="compact",
)
response = query_engine.query("What is LlamaIndex used for?")

for source in response.source_nodes:
    print(source.score, source.metadata, source.text[:200])
```

This gives an end-to-end baseline: create an index, retrieve a small number of relevant nodes, and synthesize a response. Inspecting `response.source_nodes` helps trace which content was returned. Similarity scores are ranking signals whose range and interpretation depend on the embedding model, distance metric, and vector-store implementation. Do not assume every score is a normalized probability or universally lies between zero and one.

For retrieval without answer generation, use a retriever directly:

```python
retriever = index.as_retriever(similarity_top_k=3)
nodes = retriever.retrieve("vector database algorithms")
```

This separation is useful for debugging: check whether the right evidence was retrieved before investigating the LLM’s answer synthesis.

### Response synthesis modes

The class explored `compact`, `tree_summarize`, `simple_summarize`, `refine`, and `accumulate` in examples. These are answer-synthesis strategies, not retrieval algorithms. They can trade context handling, call count, latency, and answer behavior differently. Their exact implementation and availability can vary by LlamaIndex release; confirm against the version in use. The notebook’s table is an introductory intuition, not a benchmark. In particular, “best” is query- and corpus-dependent.

## Loading and chunking documents

The documents-and-chunking notebook shows `SimpleDirectoryReader` reading PDFs from a directory with extension filtering, recursive traversal, and filename-based document IDs. The checked-out repository’s `data/research_papers/` and `data/sample_docs/` folders contain only `.gitkeep` placeholders, so a clean checkout has no supplied PDF inputs. The notebook includes a fallback to synthetic documents. A retained notebook output references the Docling technical report, indicating an earlier run with a PDF, but that PDF is not in the repository.

The class compared three splitting approaches:

1. **Sentence splitter:** aims to respect sentence boundaries while working toward a target token size and overlap. It is a useful initial baseline when preserving readable text boundaries matters.
2. **Token splitter:** targets token counts more directly. This offers tighter size control but may cut across sentence or semantic boundaries.
3. **Semantic splitter:** uses embeddings to find semantic changes between nearby sentences. It can produce variable-sized nodes and makes embedding calls. It is more expensive and should be evaluated against a simple baseline.

The refreshed notebook output for its sample PDF recorded 19 sentence nodes (mean roughly 2,845 characters), 42 token nodes (about 1,508 characters on average), and 32 semantic nodes (about 1,508 characters on average, with a one-character minimum). These counts belong to that notebook’s sample run, not to a general property of the splitters. A one-character node is a reminder to inspect outputs and enforce suitable minimums or cleanup where needed.

Example splitter code from the supplied notebook:

```python
sentence_splitter = SentenceSplitter(
    chunk_size=1024,
    chunk_overlap=200,
    separator=" ",
)
sentence_nodes = sentence_splitter.get_nodes_from_documents(sample_papers)

semantic_splitter = SemanticSplitterNodeParser(
    buffer_size=1,
    breakpoint_percentile_threshold=95,
    embed_model=Settings.embed_model,
)
semantic_nodes = semantic_splitter.get_nodes_from_documents(sample_papers)
```

Semantic splitting in this example uses an embedding model to compare sentence meaning; it is not inherently an LLM-generated chunking operation. The class discussed the trade-off between small chunks (more precise retrieval but greater chance relevant detail is outside top-k) and large chunks (more surrounding context and potentially more generation input). No chunk size is universally optimal. Evaluate with representative questions and task-specific measures.

### Chunk size and cost

The instructor suggested trying multiple chunk sizes rather than fixing one based on a rule of thumb. The supplied evaluation notebook sketches a test over chunk sizes 128, 256, 512, 1024, and 2048 with a generated question set, response time, faithfulness, and relevancy. It downloads an Uber 2021 10-K PDF, generates questions from an initial subset, then queries and evaluates each configuration. The notebook’s current cells were refreshed in November 2026, and its model names/comments do not all match the code. It should be treated as a proposed experiment template—not evidence that those sizes were actually tested in class or that any size won.

Chunk size does not change an embedding model’s output dimension. One chunk is converted to one vector of the configured dimension. However, chunking can affect embedding usage because it changes the number of chunks and input tokens sent, and it can affect answer-generation usage by changing how much retrieved text reaches the LLM. OpenAI’s documentation defines embeddings as vectors and describes configurable dimensions for applicable models; its API usage is based on input tokens. Check the embedding provider’s current [embedding guide](https://platform.openai.com/docs/guides/embeddings) and pricing for the chosen model.

## Metadata, extraction, and node relationships

The examples add basic metadata such as source, category, processing date, character/word count, chunk strategy, and flags derived from content. The class also demonstrated LLM-based `TitleExtractor` and `SummaryExtractor`. These extractors add useful retrieval/display fields but can cost money and can produce missing or incorrect values; inspect outputs before depending on them. The notebook’s own retained run showed a missing title for a node.

Metadata filters can narrow a search to a subset of documents or nodes, but metadata is not itself a better chunking method. A field may be shared by many documents, and a filter may need multiple conditions. Fields used in filtering should have consistent types and a clear schema. Keep source identifiers and provenance so results can be traced.

The parser can attach source, previous, and next relationships to nodes. The notebook also creates a simple parent/child relationship by linking detail nodes to a summary node. Such relationships can support context expansion, hierarchical retrieval, or neighboring-chunk fallback, but merely storing relationship data does not mean every vector-store query automatically expands to those nodes. Implement and test the relationship-aware retriever or post-retrieval logic explicitly.

The instructor discussed duplicate prevention with a stable document fingerprint, such as a hash, and a persistent registry that associates the source with its indexed node IDs. That can support skipping unchanged files and managing updates/deletions. A raw file hash detects byte-identical files; normalize content first if formatting differences should still count as duplicates.

## Ingestion pipelines

The notebook constructs an `IngestionPipeline` with a splitter and embedding transformation, runs it on the input documents, and then makes an index from the resulting nodes:

```python
pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=1024, chunk_overlap=200),
        Settings.embed_model,
    ],
)
nodes = pipeline.run(documents=sample_papers, show_progress=True)
index = VectorStoreIndex(nodes=nodes)
```

This makes ingestion steps explicit and customizable. The broader design point is to separate relatively infrequent document preparation from repeated query-time retrieval and response generation. Persisted indexes and external vector stores introduce additional concerns—schema/version changes, update/delete semantics, backups, access control, and re-embedding after model changes—which were not fully covered in this session.

## What was not completed in this recording

The instructor deferred persistent vector-store setup, hybrid search, reranking, and the more advanced retrieval examples to later classes. Notebook 3 in the repository contains Chroma and Qdrant examples, persistence, streaming, and metadata auto-retrieval; the repository README calls the material refreshed in November 2026. Some of those examples and their outputs are therefore supplementary/current repository material, not necessarily live demonstrations from this recording. Likewise, `extras/04_advanced_retrieval.ipynb` and `extras/05_hybrid_search_and_reranking.ipynb` are later or separate materials and should not be represented as taught in Class 30.

The class briefly discussed response evaluation, but the instructor said evaluation would receive a later lesson. The chunk-size evaluation notebook is a prepared follow-up exercise, not a set of results from this live class. Multimodal extraction and text-to-SQL were also deferred.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| Anunay — Open Knowledge Format | Is OKF suitable for RAG and proven at scale?<br>Smaller-document experiments were mentioned; very large scale was not validated. It was not a committed syllabus topic. Test on the target corpus. |
| Rahul Chouhan — images/OCR | When will image extraction be covered?<br>Deferred to multimodal material; OCR/detection mentioned. No image pipeline was built here. |
| Rahul Chouhan — evaluation | When will faithfulness/relevancy be covered?<br>Deferred to a later lesson; notebook is a template, not class results. |
| Rajeswari — metadata and chunking | Does metadata improve chunk boundaries?<br>Metadata helps filter/organize retrieval candidates; it does not automatically improve chunking. |
| Rajeswari — OKF/MCP | Is there an integration?<br>MCP is a tool/API interface; custom server can expose an application API. No built-in OKF integration identified. |
| Gaurav Garg — metadata/dedup | Can metadata repeat; how to prevent duplicate indexing?<br>Shared values are normal; combine filters. A content fingerprint in a persistent registry (Postgres/Redis) was suggested, not implemented. |
| Prana — vector payload | What is stored with each vector?<br>Vector, source text, and metadata are distinct logical fields; exact payload is backend-specific. |
| Student — faithfulness/groundedness | What do the metrics mean and when taught?<br>Instructor deferred metric definitions and workflow; no thresholds or scores were set. |

### Detailed answers and follow-ups


### Does Open Knowledge Format (OKF) work for RAG at scale?

**Anunay** asked about OKF and whether it could be used for RAG. The instructor said he had tried it with smaller documents but had not validated behavior at very large scale; it was not a committed syllabus topic. The useful follow-up is to test ingestion, retrieval quality, latency, and operational behavior on the intended corpus rather than infer scale from a small example.

### When will image extraction and evaluation be covered?

**Rahul Chouhan** asked about extracting images and evaluating retrieval/answers. The instructor deferred image handling to the later multimodal material, mentioning OCR and detection as part of that area. He also deferred systematic evaluation to a future lesson. This class did not provide a working image pipeline or completed evaluation protocol.

### Does metadata make chunks more accurate? Can OKF work with MCP?

**Rajeswari** asked about metadata for chunking accuracy and connecting OKF with MCP. The instructor clarified that metadata mainly helps filter and organize retrieval candidates; it does not automatically improve chunk boundaries. He described MCP as an interface for tools/APIs: a team can wrap its own application APIs in an MCP server, but the session did not identify a built-in OKF-MCP integration. APIs can be built first and exposed through an MCP server when useful.

### Can multiple documents share metadata? How should duplicates be detected?

**Gaurav Garg** asked whether common metadata values across files cause ambiguity and how to avoid indexing duplicates. The instructor said shared metadata values are normal; combine filters to narrow candidates. For deduplication he suggested a content fingerprint/hash stored in a separate persistent database or registry, for example Postgres or Redis. The class did not implement the registry.

### What is stored with each vector?

**Prana** asked about the storage shape. The instructor described the embedding, original text, and metadata as distinct logical fields, and suggested retaining text in the stored payload for tracing and inspection. Exact payload behavior is vector-store-specific; applications should verify what is actually persisted and returned by their adapter.

### What are faithfulness/groundedness measures, and when will evaluation be taught?

A student asked about RAGAS-style groundedness/faithfulness. The instructor deferred the metric definitions and evaluation workflow to a later evaluation lesson. The supplementary notebook mentions faithfulness and relevancy evaluators, but no class-run scores or accepted thresholds were established here.
## Key Pointers to Remember

- Start with a simple sentence splitter and inspect real nodes before adopting semantic splitting.
- Treat chunk size, overlap, top-k, embedding model, and response synthesis as jointly tunable parameters.
- Inspect retrieved source nodes before trying to fix a generated answer.
- Keep provenance and original content accessible in a backend-appropriate schema.
- Do not assume node relationships cause automatic context expansion.
- Separate prepared notebook examples from what the live class actually executed.
- Keep API keys in environment configuration and out of notebooks, transcripts, and published notes.

## Action Items After Class 30

- Build a baseline using a sentence splitter, vector index, and query engine; inspect source nodes before tuning generation.
- Compare chunk size, overlap, top-k, and response modes on representative questions.
- Inspect splitter outputs for tiny nodes and verify behavior against the installed LlamaIndex version.
- Choose persistence and payload design for the selected vector-store adapter; test update/delete behavior.
- Keep API keys in environment configuration and separate later repository examples from this live lesson.

## Source and scope notes

- **Course recording identity:** “15 Nov LlamaIndex” (2026-11-15), 3:17:10; VTT labels the instructor as `paul`, but the transcript dialogue is the instructor Krish Naik.
- **Transcript:** course recording transcript; cleaned transcript 28,856 words and 1,424 speaker turns. All sections, including the final open-floor Q&A, were read.
- **Instructor repository:** [sourangshupal/llama-index-tutorials](https://github.com/sourangshupal/llama-index-tutorials), checked-out commit `2f07a4a0f086571d39000b94431c277ae7f18455` dated 15 November 2026.
- **Reviewed files:** `01_setup_and_basics.ipynb`, `02_documents_and_chunking.ipynb`, `03_indexing_and_simple_queries.ipynb`, `Evaluating_the_Ideal_Chunk_Size_for_a_RAG_System_using_LlamaIndex.ipynb`, and README. `data/sample_docs/` and `data/research_papers/` contain placeholders only. The matching shared technical PDF was not present; notebook outputs reference a Docling report from a previous run.
- **Separated as later/extra material:** `extras/04_advanced_retrieval.ipynb` and `extras/05_hybrid_search_and_reranking.ipynb`; no claims from these are presented as Class 30 live instruction.
- **Primary references for verification:** [LlamaIndex Settings](https://docs.llamaindex.ai/en/stable/module_guides/supporting_modules/service_context_migration/), [LlamaIndex vector index](https://docs.llamaindex.ai/en/stable/module_guides/indexing/vector_store_index/), [LlamaIndex response synthesis](https://docs.llamaindex.ai/en/stable/module_guides/querying/response_synthesizers/), [LlamaIndex ingestion pipeline](https://docs.llamaindex.ai/en/stable/module_guides/loading/ingestion_pipeline/), and [OpenAI embeddings](https://platform.openai.com/docs/guides/embeddings).
- **Draft length target:** approximately 3,500–4,500 words, keeping the later-material caveat and all substantive Q&A if shortened.
