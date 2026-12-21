# Class 40: Advanced GraphRAG and Hybrid Retrieval

**Date:** 19 December 2026<br>
**Instructor:** Paul<br>
**Recording:** [Watch Class 40](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b27202fe12047244114f9e2)<br>
**Duration:** 2 hr 43 min 42 sec<br>
**Scope:** Combining Neo4j knowledge graphs with vector and BM25 retrieval; routing simple, relational, and complex questions; LlamaIndex local/global GraphRAG; graph traversal and faithfulness/relevance checks.

## Quick Updates

- This session continued the graph module with two additional notebooks: a LangChain hybrid retriever and a LlamaIndex GraphRAG workflow. The matching instructor materials are in [sourangshupal/graph-rag](https://github.com/sourangshupal/graph-rag), specifically `02_graphrag_langchain.ipynb`, `03_graphrag_llamaindex.ipynb`, and `05_graphrag_ontologies.md`.
- Neo4j Aura may pause its instance; resume it before connecting. The class also encountered an SSL certificate issue and imported the certificate to restore the connection.
- Paul previewed vector quantization, semantic caching, Self-RAG, adaptive RAG, and corrective RAG for upcoming sessions. RAPTOR was mentioned as optional hierarchical retrieval reading.
- The course description linked a “SINGLE-DUAL-STAGE” Notion page, which does not match this class. The instructor repository above provides the corresponding notebooks, so the excerpts below come from those files.

## Session map

```mermaid
flowchart TD
  D[Documents] --> C[Chunking]
  C --> V[Vector embeddings and index]
  C --> G[Graph extraction and Neo4j]
  C --> B[BM25 index]
  Q[Question] --> R[Question router]
  R -->|simple| V
  R -->|relational| G
  R -->|complex| H[Hybrid retrieval]
  V --> H
  B --> H
  G --> H
  H --> A[Answer with evidence]
```

The practical system combined retrieval paths instead of replacing the vector index with a graph. A router selected a vector path for simpler questions, Text-to-Cypher for relational questions, and hybrid retrieval for more involved questions. The exact routing labels and thresholds belong to this notebook implementation, not a general standard.

## Hybrid retrieval with Neo4j

The first notebook reused the class’s PDF loading and recursive character splitting, then sent chunks along multiple paths. Vector embeddings supported semantic search; BM25 supplied lexical matching; a graph transformer extracted entities and relationships into Neo4j. An ensemble retriever combined vector and sparse results, while graph queries supplied connected facts. The instructor noted that the LangChain ensemble retriever had moved to the `langchain-classic` package in the installed setup, so imports are version-sensitive.

The routing example separated three query shapes:

- **Simple:** retrieve passages through the vector route.
- **Relational:** generate or execute a Cypher query against the graph.
- **Complex:** combine graph and passage retrieval.

This is a useful design pattern when questions vary in structure, but a router can choose the wrong path. Evaluate routing accuracy and fallback behavior on real questions. Preserve chunk IDs and source metadata across all paths so answers can be traced back to the source document.

The notebook’s LangGraph router makes the mapping explicit:

```python
def route_query(state: GraphRAGState) -> Literal["vector", "graph", "hybrid"]:
    query_type = state.get("query_type", "simple")
    if query_type == "simple":
        return "vector"
    elif query_type == "relational":
        return "graph"
    return "hybrid"
```

This is a compact excerpt from `02_graphrag_langchain.ipynb`; it shows the demo’s route mapping, not a production classifier or a claim that the three labels are universal.

The notebook reset Neo4j before loading the new sample data because it reused an instance populated by the earlier graph-construction notebook. Resetting a shared database is destructive; isolate experiments or confirm the target database before using a reset operation. The live session also showed that connection setup and certificate configuration can fail independently of graph logic.

## LlamaIndex local and global GraphRAG

The second workflow built a graph and community summaries, then compared local and global queries. Local search focuses on relevant entities and their nearby graph context. Global search uses community summaries to synthesize themes across a corpus. The class demonstrated a hybrid option as well. The notebook’s bundled input is a 33-page climate-change guide. Paul cautioned that output quality should be checked against the source rather than judged by fluency alone.

In `03_graphrag_llamaindex.ipynb`, the query engine is configured to combine local and global context:

```python
query_engine = GraphRAGQueryEngine(
    index=index,
    graphrag_store=graphrag_store,
    llm=generation_llm,
    mode="hybrid",
    similarity_top_k=5,
)
```

Here, `similarity_top_k=5` caps the local entity context in this example; global community selection is handled separately by the notebook’s summary-selection method.

Community detection and graph traversal are distinct from vector similarity. Graph retrieval depends on extracted nodes, edges, attributes, and the configured traversal or summary-selection method. It is not automatically BM25 and is not necessarily semantic search. Current [Neo4j GraphRAG documentation](https://neo4j.com/docs/neo4j-graphrag-python/current/user_guide_rag.html) distinguishes vector, hybrid, hybrid-plus-Cypher, and text-to-Cypher retrievers. LlamaIndex’s [PropertyGraphIndex guide](https://developers.llamaindex.ai/python/framework/module_guides/indexing/lpg_index_guide/) likewise describes graph construction and multiple retrieval methods; the custom community-summary flow here is notebook-specific. A combined application can still use a vector retriever alongside graph search, as this class did.

The instructor demonstrated direct Cypher for entity counts and connected paths, then evaluated generated answers with faithfulness and answer-relevancy measures. The observed score was an exploratory result without a complete ground-truth benchmark. Treat it as a diagnostic for this sample, not proof that GraphRAG generally reduces hallucinations or achieves a fixed relevance level.

## Ontology and graph maintenance

Paul emphasized ontology design as the difficult part of graph construction, especially for unstructured documents. A schema can constrain entity and relationship extraction, but an overly strict schema may discard facts when documents vary. A permissive schema can admit inconsistent or unsupported relationships. Domain knowledge, representative data, and human review remain important; automatic ontology generation should be tested against the actual document mix.

For changing data, the Q&A recommended defining at least a first-level domain boundary and a small set of stable rules, then updating those rules as the documents evolve. A graph can combine facts from multiple documents, but additions and changes need provenance and conflict handling. The session did not provide a complete incremental-update algorithm.

The instructor described ontology as a construction-time aid: define allowed nodes and relationships for extraction and graph building. It is not ordinarily passed as a retrieval-time object; the resulting graph structure supports later traversal. The precise representation can be a prompt, structured output schema, Markdown rulebook, or another application format.

## What's Next

Paul planned to cover vector quantization and its storage impact, semantic caching for queries and responses, then Self-RAG and other adaptive or corrective RAG patterns. He also expected to finish the remaining RAG module topics before moving to fine-tuning.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| Should a changing GraphRAG system rebuild the entire graph for every new document? | A graph may contain data from many documents, but define stable domain boundaries and rules first. Update rules when the source structure changes; the class did not specify a complete change-detection or migration method. |
| Where is an ontology stored, and what format should it use? | It is a rulebook describing allowed entities and relationships. It may be represented in Markdown or structured output, among other formats; choose the shape the extraction application can validate. |
| When is the ontology supplied to the LLM? | During graph construction, where it constrains entity and relationship extraction. Paul clarified that the ontology itself is not a retrieval-time input; graph structure improves later retrieval. |
| Does graph retrieval compare a question with vectors like a vector database? | Not in the demonstrated graph-only route. Local search used graph entities, attributes, communities, and connected relationships; the session also combined graph results with vector retrieval in the hybrid path. |
| How can graph retrieval move between entities? | Traversal follows stored relationships. The allowable depth and starting entities affect results; unbounded traversal can return too much context. |
| How can teams design ontologies for unstructured data? | The instructor said robust automatic solutions remain difficult. Domain experts and annotation/review are still useful, because document variation can violate strict rules or cause extraction to invent relations. |

## Key Pointers to Remember

- Hybrid RAG can combine vector, BM25, and graph retrieval to cover different question types.
- Route questions by their information need and measure routing errors and fallback behavior.
- Graph search follows entities, attributes, communities, and relationships; it is not inherently vector similarity.
- Keep source provenance attached to chunks and extracted graph facts.
- An ontology guides graph construction; strict rules can lose facts when unstructured documents vary.
- Treat a small demo’s relevance or faithfulness score as a diagnostic, not a benchmark result.
- Use a dedicated Neo4j test instance before any reset operation.

## Instructor Materials

- [Instructor repository and setup notes](https://github.com/sourangshupal/graph-rag)
- [LangChain and Neo4j hybrid retrieval notebook](https://github.com/sourangshupal/graph-rag/blob/GraphRAG/02_graphrag_langchain.ipynb)
- [LlamaIndex GraphRAG notebook](https://github.com/sourangshupal/graph-rag/blob/GraphRAG/03_graphrag_llamaindex.ipynb)
- [Ontology design notes](https://github.com/sourangshupal/graph-rag/blob/GraphRAG/05_graphrag_ontologies.md)
- The notebook sample corpus is the repository’s `data/Understanding_Climate_Change.pdf` (33 pages).

## Action Items After Class 40

- [ ] Compare vector, BM25, graph, and hybrid routes on a small question set with source-grounded expected answers.
- [ ] Inspect extracted nodes and edges for unsupported relations and missing provenance.
- [ ] Test an ontology against documents with different structures before applying it to the full corpus.

---

*Notes compiled from the full Class 40 transcript and the course recording — “19 Dec Advanced RAG,” Production AI Engineering, Krish Naik Academy.*
