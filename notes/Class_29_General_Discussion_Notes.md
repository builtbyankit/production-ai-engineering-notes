# Class 29: General Discussion and Course Roadmap

**Date:** 14 November 2026<br>
**Recording:** [Watch General Discussion](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6af8a335092a3ac3861eb4d2)<br>
**Instructor:** Krish Naik<br>
**Duration:** 53 min 58 sec
## Session summary

This was a planning and open-discussion session rather than a technical lecture. Krish Naik said at the start that there was no new topic being taught. The class reviewed which foundations had been covered, answered questions about upcoming subjects, and clarified course logistics. Treat the roadmap and tool preferences below as what the instructor said on this date, not as a guaranteed schedule or universal recommendations.

The next class was announced as the start of LlamaIndex. The instructor estimated that the LlamaIndex module could take five or six sections. Other topics mentioned for later included remaining LangChain material, text-to-SQL, multimodal RAG, hybrid search and reranking, deep agents, middleware, scaling laws, fine-tuning, model distillation, and smaller language models. These items were discussed as plans or possibilities; no firm dates were committed to in this session.

## Quick Updates

- This was a general discussion, not a new technical lecture.
- LangChain foundations, LangSmith, RAG, and core LangGraph concepts were considered covered.
- LlamaIndex was announced for the next class, with an estimate of five or six sections.
- Text-to-SQL, multimodal retrieval, hybrid search, reranking, fine-tuning, and deployment remained future topics.
- The course listing exposed a transcript only; no matching PDF, notebook, or code was available.

## What's Next

LlamaIndex was announced for the next class. Later subjects included remaining LangChain and retrieval topics, multimodal work, fine-tuning, distillation, scaling laws, and deployment. Dates and final ordering were not fixed in this discussion.

## Course progress and roadmap

The instructor considered the course’s introductory LangChain material, LangSmith, RAG, and core LangGraph concepts covered. He named foundations such as graph state, nodes, and edges. The class discussed whether every student had already reached hybrid search and reranking; those were still viewed as follow-on material rather than something completed by everyone.

The announced sequence was to begin LlamaIndex the following day, then return to remaining LangChain topics and broader retrieval subjects. Text-to-SQL and multimodal work were deferred. The instructor said multimodal retrieval would need to handle OCR and document layout, modality-specific embeddings or retrieval, reranking, and metadata that identifies the content type. He anticipated GPU resources for some of that work, but this session did not demonstrate a multimodal pipeline.

Later modules were described as including fine-tuning and deployment-related material. The instructor connected one project idea with fine-tuning and another with distillation or small language models. Scaling laws, including Kaplan- and Chinchilla-style discussions, were also mentioned. The class did not teach these methods or settle the project specifications.

## Framework and tooling perspective

The instructor said he personally prefers LlamaIndex for some advanced data ingestion, parsing, query-engine, and response-synthesis workflows. He also emphasized that many concepts overlap with LangChain and that syntax and ecosystem conventions account for much of the practical difference. He did not offer a controlled feature-by-feature comparison or claim that one framework is always superior.

He expressed a personal preference for PydanticAI over LangGraph for some agent tasks, describing it as requiring fewer lines in his experience. This was an opinion, not a benchmark. He also mentioned Langfuse as an option for teams wanting a self-hosted alternative to a hosted observability service. The decision should depend on hosting, integrations, team familiarity, and operational needs.

For a straightforward LLM-as-judge call, the instructor said a separate orchestration framework is not required: a provider SDK call and ordinary application logic can be enough. More complex evaluation pipelines may still benefit from a framework, batching, and experiment tracking.

## Practical engineering notes from the discussion

### Selecting a vector database

In response to a question about enterprise vector-database selection, the instructor recommended first deciding whether the deployment should be managed or self-hosted. Then compare the requirements that matter to the workload: existing database stack, scale, filtering, sparse and dense vectors, hybrid search, geospatial data, operations, and cost. He named Milvus/Zilliz and Qdrant as personal favorites and mentioned pgvector when an organization already relies on PostgreSQL. These were his preferences based on experience, not a comparative benchmark or procurement recommendation.

### Choosing embedding dimensions

The discussion distinguished model choice from vector dimensionality. A model’s output dimension affects vector storage and similarity-search work; the quality and behavior of a given dimension depend on the model and any supported dimensionality-reduction method. The instructor favored models with Matryoshka Representation Learning (MRL) support because they can expose shorter vectors for a storage/quality trade-off. He suggested testing a few dimensions against representative queries and the actual corpus rather than selecting a dimension by convention.

An embedding dimension is the number of values in each vector. It is not the number of tokens in a text chunk. A chunk is embedded into one vector of the model’s configured output dimension. For token-billed embedding APIs, the amount of input text still affects usage cost, so chunking and embedding cost are related through the number of input tokens and number of chunks, even though they are different parameters. OpenAI documents configurable output dimensions for its third-generation embedding models and token-based input billing: [Embeddings guide](https://platform.openai.com/docs/guides/embeddings).

### Attention, KV cache, and FlashAttention

Sivasai asked about multi-head latent attention (MLA), rotary positional embeddings (RoPE), and how such ideas fit together in an implementation. The instructor said the course would cover selected fundamentals rather than reproducing a full production model implementation. The complete combination depends on the architecture and model code; this discussion did not provide a working implementation.

The instructor separated FlashAttention from attention architecture choices such as grouped-query attention (GQA) or MLA. FlashAttention is an IO-aware exact-attention algorithm/kernel that reduces data movement between GPU memory levels; GQA and MLA describe attention/KV representation choices. They address related performance constraints but are not interchangeable features. The instructor noted that modern PyTorch scaled-dot-product attention can select optimized backends where supported, while installing specialized CUDA kernels can introduce device, version, and compatibility requirements. See the primary [FlashAttention paper](https://arxiv.org/abs/2205.14135) and [PyTorch scaled-dot-product attention documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

### Metadata, filtering, and duplicate detection

The discussion treated metadata as useful for narrowing candidate documents and recording provenance. If many records share a value, combine filters or use structured/nested filters where the vector store supports them; a metadata field is not guaranteed to uniquely identify a document. Metadata filtering is a retrieval constraint, not a substitute for a content-based relevance signal.

For duplicate detection, the instructor suggested computing a stable fingerprint such as SHA-256 and storing it in a durable registry or database such as PostgreSQL or Redis. A file hash catches byte-identical files; if semantically identical documents can have different formatting, a normalized-content or chunk-level strategy may also be needed. The class did not build or test this approach.

The instructor described a stored vector record as having distinct logical parts: the embedding vector, source text or content, and metadata. Keeping the original text available can help with tracing and display, but the exact payload design depends on the vector database and application. Not every backend has the same field layout or automatically stores text.

### MCP and application data

In response to a question about integrating an “Open Knowledge Format” (OKF) with MCP, the instructor separated the data/retrieval layer from the tool/API layer. An MCP server can expose an application’s existing APIs as tools; MCP does not itself define a special OKF ingestion or retrieval integration. A team could build a server that wraps its own APIs, then add an MCP interface if there is a use case. The instructor said OKF had been tried on smaller material but had not been validated at very large scale, and it was not a committed syllabus topic.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| Aiswarya — vector DB and dimensions | Enterprise database choice; 384 vs. 1,536 embedding dimensions?<br>Decide hosted/self-managed, then compare stack, hybrid/sparse-dense retrieval, filtering, geospatial needs, scale, and operations. Milvus/Zilliz, Qdrant, and pgvector were personal suggestions. Benchmark supported dimensions for quality/storage/latency; no universal result. |
| Sivasai Bhavanasi — MLA, RoPE, KV cache | How do attention methods fit together?<br>Course covers selected concepts, not a full model implementation. FlashAttention is an IO/kernel technique; GQA/MLA are architectural choices. SDPA may select optimized backends; specialized CUDA kernels have compatibility needs. No code was provided. |
| Gaurav Garg — framework choice, voice agents | LangGraph vs. LlamaIndex? Are voice agents in scope?<br>No universal framework comparison; instructor shared personal preferences for LlamaIndex in some data/query work and PydanticAI for some agents. LiveKit-style voice agents were outside the syllabus. |
| LLM-as-a-judge | Is a framework required?<br>A basic judge call can use provider SDK plus application code; frameworks are optional for complex orchestration/evaluation. |
| Sampath Kumar — RAG memory | How should memory fit custom RAG?<br>Captions do not preserve a reliable answer; no implementation was demonstrated. Unresolved. |
| Debajyoti Mukhopadhyay — GPU/CUDA | What if students lack GPUs?<br>Use cloud GPU instances as needed; no GPU purchase required. Apple Silicon support differs from CUDA; parity was not promised. |
| Rahul Chouhan — inference/quantization | When are inference engines and formats covered?<br>Later, after fine-tuning; no serving stack was taught here. |
| V23C3 — medical super-resolution | What method to use?<br>SRGAN/ESRGAN and diffusion were mentioned as context, not as validated medical advice. Instructor asked for project details. |
| Anunay — OKF scale | Is OKF in syllabus and proven at scale?<br>Small-document use was mentioned; very large scale was not established and OKF was not a committed syllabus topic. |
| Rajeswari — metadata/MCP | Does metadata improve chunking; how does OKF relate to MCP?<br>Metadata helps filtering/provenance, not chunk boundaries. MCP exposes APIs/tools; no built-in OKF integration identified. |
| Gaurav Garg — duplicate data | Can metadata repeat; how to deduplicate?<br>Shared metadata is normal; combine filters. A content fingerprint in persistent storage (Postgres/Redis) was suggested, not implemented. |
| Prana — vector storage | What is stored with a vector?<br>Vector, text, and metadata are logically distinct; payload schema depends on backend. Retain source text when useful for traceability. |
| Sridhar K — class resources | Are handwritten notes available?<br>Instructor would check with operations. Only transcript was listed; no matching PDF/notebook was available. |

### Detailed answers and follow-ups


### How should a team choose a vector database?

**Aiswarya** asked about choosing a vector database for an enterprise project. The instructor’s sequence was to decide hosted versus self-managed first, then compare required features and the existing stack. He cited support for hybrid and sparse/dense retrieval, filtering, geospatial data, and operational needs. His own preferences were Milvus/Zilliz and Qdrant, with pgvector worth considering when PostgreSQL is already central. No benchmark or universal ranking was provided.

### What embedding dimension should we use?

**Aiswarya** also asked about dimensions such as 384 versus 1,536. The instructor recommended considering MRL-capable models and benchmarking multiple output sizes against quality, storage, and performance needs. He spoke of dimensions around 768, 1,024, 1,536, or larger as possible choices, but the answer depends on the selected model and its supported dimensions. The session supplied no evaluation results.

### How do MLA, RoPE, and KV-cache techniques fit together?

**Sivasai Bhavanasi** asked about implementing MLA with RoPE and other attention pieces. The instructor said the course would cover the essential ideas but would not recreate a full model’s internal implementation. A small illustrative snippet might be shared separately; no complete code was delivered during this class. He also separated FlashAttention as a kernel/IO technique from GQA or MLA as architectural choices. He noted that PyTorch SDPA may select a suitable backend automatically, while specialized FlashAttention installation can require compatible CUDA and hardware.

### Which framework should I use, and are voice agents included?

**Gaurav Garg** asked about the industry choice between LangGraph and LlamaIndex. The instructor declined to make a definitive comparison, saying the concepts overlap while the ecosystems and syntax differ. He shared personal preferences for LlamaIndex for some data/query tasks and PydanticAI for some agent workflows. He said voice-agent systems such as LiveKit were outside the current syllabus; text-to-speech might be mentioned, but no voice-agent implementation was promised.

### Do I need an orchestration framework for LLM-as-a-judge?

The instructor answered that a simple evaluation call can be made directly with the model provider’s SDK and application code. A framework is optional for orchestration, batching, or experiment management rather than a prerequisite for the basic judge call.

### What is the status of multimodal RAG?

The instructor said multimodal work was planned for later, after the upcoming LlamaIndex material. He outlined OCR and layout parsing, modality-specific embeddings/retrieval, reranking, and metadata. He expected GPU-backed work to be relevant, but the session did not provide code or a delivery date.

### How should memory be added to a custom RAG application?

**Sampath Kumar** asked a question about memory in a custom RAG setup. The captioned exchange is garbled and does not preserve a concrete implementation answer. The class moved from the scheduled discussion to open questions, but no reliable design or code can be reconstructed from this transcript. This remains a follow-up question rather than an answer to infer.

### How will students use GPUs and CUDA?

**Debajyoti Mukhopadhyay** asked why GPU/CUDA material matters if learners do not own GPUs. The instructor clarified that the course could use cloud GPU instances and setup instructions rather than requiring students to buy a GPU. For Apple Silicon, local acceleration and available software backends differ from CUDA; the class did not establish that every example would work identically on every Mac.

### When will inference engines, quantization, and deployment be covered?

**Rahul Chouhan** asked about inference engines and quantization. The instructor placed deployment and model-format details later in the course, after the fine-tuning material. He did not enumerate or teach a particular serving stack in this session. Course-community access questions were administrative follow-ups.

### Can the course recommend a path for medical-image super-resolution?

**V23C3** asked about super-resolution for medical images. The instructor mentioned his past work with SRGAN/ESRGAN and said diffusion methods are another research direction, but he did not prescribe a validated medical workflow. He requested that the student send project details for a more useful follow-up. No clinical or technical recommendation was settled in the class.

### Is OKF part of the syllabus, and does it scale?

**Anunay** asked about Open Knowledge Format for RAG. The instructor said he had tested it on smaller documents but had not established its behavior at billions-of-record scale; he did not commit it to the syllabus. Scaling requires workload-specific experiments.

### How does metadata relate to chunking, and can OKF be exposed through MCP?

**Rajeswari** asked whether metadata improves chunking and about connecting OKF to MCP. The instructor clarified that metadata primarily helps filter/search and carry context; it does not automatically make chunk boundaries more accurate. MCP is an API/tool interface, so an application could expose its own OKF-related API through a custom server, but the session did not identify a built-in integration.

### Can documents share metadata values? How do I deduplicate them?

**Gaurav Garg** followed up that different documents may have identical metadata. The instructor agreed and suggested combining filters when necessary. For duplicate detection, he proposed content fingerprints (for example, a SHA-256 hash) stored in a separate durable system such as Postgres or Redis. This was a design suggestion, not a demonstrated implementation.

### What does a vector record contain?

**Prana** asked how metadata is stored. The instructor described vector, text/content, and metadata as separate logical parts of a record and suggested retaining source text in the stored payload when useful for inspection or retrieval. The precise schema is backend-dependent.

### What about handwritten notes and other class resources?

**Sridhar K** asked about handwritten notes/resources; the instructor said he would check with the operations team. The course listing for this class exposed the transcript only. No PDF, notebook, or code supplement was available to verify or include.
## Key Pointers to Remember

- The next announced class begins LlamaIndex; the instructor expected several sessions for that module.
- Treat the remaining curriculum sequence as tentative. Text-to-SQL, multimodal RAG, retrieval improvements, fine-tuning, and deployment were planned for later.
- Select vector stores and embedding dimensions by workload requirements and measured trade-offs.
- Keep retrieval architecture, model architecture, attention kernels, and tool/API interfaces conceptually distinct.
- This recording is a discussion record, not a technical implementation lesson. It contains no supplied code artifact.

## Action Items After Class 29

- Join the announced LlamaIndex session and follow the course sequence as published.
- Compare vector-store features and embedding dimensions against a concrete workload before choosing.
- Keep roadmap statements tentative until a class or resource is released.
- Follow up with project details for unresolved RAG-memory or medical-imaging questions.

## Source and scope notes

- **Course recording identity:** “14 Nov - General Discussion” (2026-11-14), 53:58.
- **Transcript:** course recording transcript; cleaned transcript: 9,093 words across 478 speaker turns.
- **Course resources:** transcript only in the listing. No matching instructor PDF or notebook was supplied. The instructor mentioned possible follow-up snippets and operations-team materials but did not provide them in this recording.
- **Technical references checked:** [FlashAttention paper](https://arxiv.org/abs/2205.14135), [PyTorch SDPA API](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), and [OpenAI embeddings guide](https://platform.openai.com/docs/guides/embeddings).
- **Draft length target:** approximately 2,800–3,400 words; preserve the unresolved memory question as unresolved if shortening.
