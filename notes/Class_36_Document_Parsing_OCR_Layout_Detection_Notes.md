# Class 36: Document Parsing with OCR and Layout Detection

**Date:** 12 December 2026<br>
**Instructor:** Paul<br>
**Recording:** [Watch Class 36](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b1debea0a8643df86be80dd)<br>
**Duration:** 2 hr 46 min 31 sec (course player; transcript cues continue to 3 hr 9 min 41 sec)<br>
**Scope:** Single-stage and dual-stage document parsers, OCR versus layout detection, model and hosted-service tradeoffs, and practical tests on text, images, and tables.

## Quick Updates

- This session continued the multimodal/RAG data-parsing module. The next lesson was announced as graph RAG; later sessions were expected to cover vectorless retrieval.
- Paul shared a Notion resource titled “SINGLE-DUAL-STAGE” and a repository with OCR comparison examples. The notebook/source code was not attached to the transcript itself.
- The recorded transcript and player duration disagree by roughly 23 minutes; both values are retained above so the discrepancy is visible.

## Session map

```mermaid
flowchart TD
  PDF[Document page] --> PRE[Preprocess: rotate, deskew, improve contrast]
  PRE --> CHOICE{Parsing approach}
  CHOICE -->|Single-stage| ONE[One model predicts layout and reads text]
  CHOICE -->|Dual-stage| L[Layout detector]
  L --> BOX[Regions / bounding boxes and labels]
  BOX --> OCR[OCR or recognizer reads each region]
  ONE --> STRUCT[Structured text, tables, figures, and page metadata]
  OCR --> STRUCT
  STRUCT --> CHUNK[Chunk and attach provenance / modality]
  CHUNK --> RET[Retrieval index]
```

The main lesson was to distinguish locating document regions from recognizing their contents. OCR quality cannot repair a layout detector that missed a region or drew the wrong box. Parsing produces structured evidence for later chunking and retrieval; it does not decide what two pieces of information mean in relation to one another.

## Single-stage and dual-stage approaches

- **Single-stage:** one model or pipeline handles layout understanding and text recognition together. It is simpler to configure and can be faster to evaluate, but its output granularity and control depend on that model.
- **Dual-stage:** a layout detector first identifies regions such as paragraphs, headings, tables, figures, captions, or footers; a separate OCR/recognition model processes those regions. Components can be swapped independently, but the pipeline needs more integration, memory, and tuning.

Paul described the layout output as regions with boxes and labels. Coordinate conventions vary across tools: some use two corners, some use a center plus width and height, and some normalize coordinates. Read the selected model’s schema instead of assuming a universal `x1, y1, x2, y2` ordering.

The class compared hosted products—including Mistral and cloud document services—with open models and local parsers. The discussed open-source ecosystem included Docling/Granite-Docling, MinerU, PaddleOCR/PP-DocLayout, Surya, Chandra, Indra, OCRia, and other model families. The list reflected the class discussion and the instructor’s testing, not an exhaustive or current ranking.

## What the demonstrations showed

Paul compared outputs from sample research-paper pages containing prose, tables, figures, captions, and complex layouts. He emphasized that model results can differ substantially by page type:

- A lightweight OCRia Nano-style pipeline extracted ordinary text and some table structure from the sample, but missed image content and struggled with more complex pages.
- Indra’s lightweight demo handled text and section-like blocks reasonably in the pages shown, but did not reliably capture image content.
- A smaller Granite-Docling model took longer in the demonstrated environment but handled text, a table, and some image/caption structure more completely in that sample.
- MinerU and combinations such as PP-DocLayout plus a separate OCR model were presented as stronger options for complex layouts, with higher compute and operating requirements.
- Hosted products could return richer structured output, including headings, tables, figures, and image descriptions. Such quality and pricing are vendor- and version-dependent.

These were visual spot checks on one research paper, not a controlled benchmark. The instructor explicitly invited students to test the same systems on harder and lower-quality documents. Do not treat the one-document comparison, model sizes, download counts, or live performance observations as general rankings.

## Model choice and operating cost

Start with the documents and constraints: language, scan quality, skew/orientation, tables, figures, required structure, latency, volume, data sensitivity, and where the workload must run. A small model may be sufficient for clean prose and ordinary tables; complex or image-heavy pages may justify a larger parser. Measure total cost at the expected volume, including hosted API fees or self-hosted GPU capacity, storage, scaling, maintenance, and retries.

The class discussed managed services such as AWS Textract, Azure Document Intelligence, and Google document/vision APIs alongside open-source parsers. Hosted services reduce model-serving work but create vendor, data-handling, quota, and per-page-cost considerations. Self-hosting can reduce variable API costs at sustained volume, but transfers deployment, hardware, reliability, scaling, and security operations to the team.

For OCR/layout evaluation, retain page IDs and region labels; sample ordinary pages and failure-prone pages separately. Compare whether text is present, whether it is associated with the correct region, and whether tables/figures preserve the relationships needed downstream. A bounding box that misses a paragraph or splits a table can cause retrieval errors even when the OCR model itself reads every detected word correctly.

The instructor demonstrated local/web apps and a Docker-served OCR endpoint. A temporary tunnel such as ngrok can help expose a development server for a demo, but it is not a production security design. Never put API keys or tunnel tokens in a public notebook or repository; use a secrets manager and restricted network access for deployed services.

## From parsing to RAG data

The class treated OCR and layout extraction as an ingestion stage. After parsing, an application still needs to choose chunk boundaries, preserve page and source metadata, label modality where relevant, and decide how to connect related sections or references. Parsing does not itself create semantic context or resolve “see page 12” references; those require application logic, graph relationships, or another retrieval design.

For mixed documents, a structured representation can label text, table, figure, image, and caption regions separately. That lets downstream retrieval route or render the correct evidence, but the schema should preserve order and provenance. If cross-page relationships matter, explicitly represent them instead of expecting OCR to infer them.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| What is the difference between OCR, a VLM, and vLLM? | OCR recognizes text; a vision-language model can interpret images and text; vLLM is a model-serving framework. They address different parts of a system. |
| If layout detection fails, should a stronger OCR model fix it? | No. Recognition operates on the supplied regions; improve or replace the detector and preprocessing first, then assess OCR separately. |
| Which layout detectors were used in the examples? | The instructor named PP-DocLayout and EuroDoc-style layout models, and noted that MinerU uses its own YOLO-based layout component. Confirm the current implementation and model card before adopting a specific pairing. |
| Can an OCR parser extract contract fields and infer which dates or dividends are related? | Parsing should preserve text and layout; it does not create semantic relationships. Add domain-specific extraction/validation logic or a later model step, and validate it against the contracts. |
| How many metadata fields should be stored, and can an LLM create an ontology for each chunk? | There is no fixed field count; derive fields from the retrieval/use case. LLM extraction can work, but calling it for every chunk can be expensive; consider entity models, document-level extraction, and a measured scope. |
| For a large Confluence corpus, should data be embedded or fetched through MCP/API on demand? | If many users can ask across the full corpus, indexed retrieval may fit; if access is narrow, direct access plus a strong metadata hierarchy can avoid indexing every page. Account for authorization boundaries, API quotas, freshness, and concurrency. |
| How should sensitive content be detected? | Define the organization’s data classes and policies first, then use applicable guardrails or custom rules. The discussion did not establish that any one guardrail product detects all sensitive material. |
| Are ontologies part of agent frameworks? | The instructor placed ontology work in the graph/knowledge-graph discussion and described it as separate from agents. The graph module was scheduled for a later session. |

## What's Next

- The next class was announced as graph RAG and environment setup.
- Graph hierarchies, ontologies, and vectorless approaches were planned for later lessons.

## Key Pointers to Remember

- Layout detection finds and labels regions; OCR recognizes text inside them.
- In a dual-stage parser, errors in the first stage can cascade into the second.
- Coordinate formats and output schemas differ by model; inspect each model’s documentation.
- A few visually inspected pages are not a benchmark; test representative documents and known hard cases.
- Parsing extracts structure. Relationship inference, metadata design, chunking, and retrieval remain application responsibilities.
- Choose hosted versus self-hosted processing with volume, sensitivity, latency, and operations cost in view.

## Action Items After Class 36

- [ ] Compare at least two parser pipelines on the same clean, complex, and low-quality pages.
- [ ] Record text accuracy, region coverage, table/figure handling, latency, and cost separately.
- [ ] Preserve source/page IDs and region labels through chunking and retrieval.
- [ ] Define authorization and freshness requirements before selecting embeddings or direct API/MCP retrieval.

## Further Reading

- [Docling documentation](https://docling-project.github.io/docling/)
- [MinerU documentation](https://opendatalab.github.io/MinerU/)
- [PaddleOCR documentation](https://paddlepaddle.github.io/PaddleOCR/)
- [IBM Granite-Docling model card](https://huggingface.co/ibm-granite/granite-docling-258M)
- [Amazon Textract documentation](https://docs.aws.amazon.com/textract/)
- [Azure AI Document Intelligence documentation](https://learn.microsoft.com/azure/ai-services/document-intelligence/)

*Notes compiled from the full Class 36 transcript and the linked “SINGLE-DUAL-STAGE” course resource — “12 Dec Introduction to RAG part 3,” Production AI Engineering, Krish Naik Academy.*
