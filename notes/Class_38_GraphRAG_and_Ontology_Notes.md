# Class 38: GraphRAG, Ontologies, and Knowledge Graph Construction

**Date:** 13 December 2026  
**Instructor:** Krish Naik  
**Recording:** [Watch Class 38](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b1f475e165d4790c0b39300)  
**Duration:** 2 hr 58 min 21 sec  
**Scope:** Microsoft GraphRAG’s indexing and query flow; graph entities, relationships, and communities; ontology design; entity extraction and deduplication; and a Neo4j-backed implementation walkthrough.

## Quick Updates

- The session set up a Neo4j Aura instance for the live walkthrough; local and Docker installations were also mentioned.
- The instructor used an attention research paper as a sample dataset and showed a LangChain graph extraction workflow. He planned to continue with additional notebooks and ontology work in a later session.
- The course’s linked Notion page is titled “SINGLE DUAL STAGE.” It was not accessible during note preparation, so this note records the transcript and official public documentation without claiming to reproduce the instructor’s notebook code.

## Session map

```mermaid
flowchart TD
  A[Source documents] --> B[Parse and chunk]
  B --> C[Extract entities, relationships, and claims]
  C --> D[Normalize and resolve duplicate entities]
  D --> E[Build knowledge graph]
  E --> F[Detect graph communities]
  F --> G[Summarize communities]
  H[User question] --> I[Select relevant graph evidence]
  G --> I
  I --> J[Local or global answer]
  J --> K[Answer with source references]
```

The class moved from the original GraphRAG paper to schema design and a practical Neo4j workflow. Treat the diagram as the conceptual path discussed in class. Current Microsoft GraphRAG documentation describes a configurable index that extracts entities, relationships, and claims, detects communities, builds multi-level summaries, and embeds text; its query layer includes global, local, DRIFT, and basic search modes. A graph can therefore complement vector retrieval; it does not require removing vector search. [Microsoft GraphRAG overview](https://microsoft.github.io/graphrag/), [indexing overview](https://microsoft.github.io/graphrag/index/overview/)

## Why add a graph to RAG?

Vector retrieval is useful for finding passages semantically close to a query. It can be less direct when an answer depends on relationships spread across several documents, or asks for a corpus-wide synthesis such as “What themes recur across this collection?” A graph adds explicit entities and typed relationships that retrieval can traverse, while community summaries support broader, corpus-level questions.

The lecture contrasted these query shapes:

- **Local questions** focus on a particular entity or a small connected region: for example, who authored a model, which institution they worked at, and what dataset evaluated it.
- **Global questions** ask for patterns across many communities: for example, the main themes across a large collection.

These are different retrieval tasks, not a universal rule that graph search always outperforms vector search. Baseline vector RAG remains useful for direct passage lookup; GraphRAG adds indexing and query-time work, including LLM-based extraction and summarization. Compare both against representative questions and the cost, latency, and quality targets of the application. Microsoft’s docs describe basic search alongside local and global modes, and frame graph summaries as useful for questions needing corpus-wide synthesis.

### GraphRAG’s index and query stages

During indexing, source documents are split into text units. The pipeline extracts entities, relationships, and claims; creates a graph index; clusters the graph hierarchically with Leiden community detection; and summarizes communities from lower to higher levels. The exact extraction and summary workflows are configurable.

At query time, the class explained a **map-and-reduce** pattern for global questions: the query is considered against community summaries, relevant communities produce partial responses, and those responses are combined into a final answer. Local search instead focuses on specific entities and their connected evidence. Preserve links from extracted graph facts back to source chunks or documents so generated answers can be checked against original material.

```mermaid
sequenceDiagram
  participant U as User
  participant Q as Query layer
  participant C as Graph communities
  participant L as LLM
  U->>Q: Ask a corpus-wide question
  Q->>C: Select relevant community summaries
  par Community responses
    C->>L: Summary + question
    L-->>Q: Partial answer A
  and
    C->>L: Summary + question
    L-->>Q: Partial answer B
  end
  Q->>L: Combine supported partial answers
  L-->>U: Global answer with evidence
```

The original Microsoft paper presents a research design and reported results on its evaluated data; do not treat those benchmark claims as a guarantee for another corpus. Parsing quality, chunk boundaries, entity resolution, graph coverage, prompts, and source structure all affect the resulting graph. See [the original GraphRAG paper](https://arxiv.org/abs/2404.16130) and the [current project documentation](https://microsoft.github.io/graphrag/).

## Entities, edges, claims, and communities

A **node** represents an entity such as a person, organization, model, paper, location, or dataset. A **relationship** (edge) names a connection between nodes, such as `AUTHORED`, `WORKS_AT`, `EVALUATED_ON`, or `HAS_SKILL`. The instructor’s example linked a person to an engineering role, employer, skills, and the employer’s location.

Graph extraction from chunks often yields repeated mentions: “Microsoft,” “Microsoft Corporation,” and “Microsoft company” may refer to the same organization. Keep canonical entity identity separate from the surface forms found in text. Store provenance such as the source chunk and document so a reviewer can trace each graph fact to evidence. The paper also discusses claims—short factual statements extracted from text—and associates them with the graph rather than treating them as unqualified truth.

A **community** is a cluster of connected graph elements detected by a graph algorithm. In the paper’s pipeline, Leiden is applied to the graph; it is not ordinary k-means over raw text vectors. The hierarchy supports summaries at different levels, from leaf communities to broader groups. Querying and summarizing all communities can be expensive, so the retrieval strategy should select and bound work based on the question and system budget.

The lecture simplified local/global search as one community versus multiple communities. That is a helpful mental model, but actual framework behavior depends on the query mode and implementation. See [GraphRAG query modes](https://microsoft.github.io/graphrag/query/overview/) for current mode descriptions.

## Ontologies make graph extraction more consistent

An ontology is a domain schema that describes the kinds of entities, relationships, properties, and constraints expected in a graph. The instructor emphasized that this work depends on understanding the source data and often benefits from domain experts. It is iterative: an initial schema will miss edge cases and should be refined as new documents arrive.

For an employee domain, an initial schema might define classes such as `Person`, `Employee`, `Engineer`, `Organization`, `Skill`, and `Location`; relationships such as `WORKS_AT`, `HAS_SKILL`, and `LOCATED_IN`; and properties such as a person’s name or an organization’s name. A hierarchy can express that a machine-learning engineer is an engineer, an engineer is an employee, and an employee is a person. Keep relationship direction and meaning explicit. For example, “the organization’s office is in Redmond” does not prove that its employee lives there.

The ontology belongs at two points in a reliable pipeline:

1. **During extraction:** constrain the extraction prompt or model so entity labels and relationship types follow the schema.
2. **During graph construction:** validate, normalize, and store extracted objects against the same schema.

Adding constraints only after extraction can leave inconsistent entity labels and relationships embedded in the generated graph. A useful starting approach from the Q&A was to try a small, representative subset, compare several candidate schemas, identify recurring rules, and then validate the schema on a different subset. This is a design workflow, not a promise that a few sample documents are sufficient for enterprise coverage.

The instructor distinguished the schema from the knowledge graph itself: the ontology describes permitted concepts and connections; the graph contains specific entities and facts extracted from data. The original GraphRAG paper does not require this ontology layer, so adding one changes the extraction and validation workflow. For production, document schema versions and decide how new or revised classes, edges, and source facts are migrated.

## Extraction, normalization, and duplicate resolution

The live walkthrough used a research paper and described a chunk-to-graph flow:

1. Load the source files and split them into chunks; the demo used a recursive character splitter with a 512-character setting.
2. Send chunks to a graph extraction component with allowed node types, relationship types, and properties.
3. Inspect the extracted node and edge objects before writing them to Neo4j.
4. Resolve duplicate and inconsistent entities. The instructor described string normalization, then embedding similarity for likely aliases, followed by updating graph objects to use a canonical name.
5. Write graph documents to Neo4j and inspect the stored schema, nodes, relationships, and source chunks.
6. Query the graph with Cypher directly or use a natural-language-to-graph-query chain, while inspecting generated queries and their returned evidence.

The class discussed a `GraphDocument`-style object and a LangChain graph transformer, but the associated notebook was not accessible for this review. No notebook code is reproduced here. Before using the demo’s component names, strictness settings, imports, or version-specific API, check the [current LangChain documentation](https://python.langchain.com/docs/) and the installed package version. The instructor’s live run also encountered connection/import setup issues and examined extraction results for duplicated or overly broad relations, reinforcing the need to inspect the graph before treating it as complete.

String normalization can collapse simple spelling or casing variants, but it cannot safely resolve all aliases. Similarity-based matching can also merge distinct entities if the threshold or context is poor. Keep an auditable alias-to-canonical mapping, preserve source evidence, and review ambiguous merges. Evaluate extraction precision and recall on a labeled sample before scaling the pipeline.

The session mentioned lightweight NER and relation-extraction models as alternatives to calling an LLM for every chunk, and using an LLM-based extraction tool as another stage. These were instructor recommendations, not comparative results from a controlled benchmark. Test candidate extractors against your document types and ontology before selecting one.

## Neo4j, Aura, and Cypher

For the demo, the instructor created a Neo4j Aura instance, copied its instance-specific URI and credentials into a local environment file, and connected from the notebook. Credentials are unique to each instance and should be kept private; do not commit a populated `.env` file. Neo4j’s current guidance lists the Aura connection URI, username, and password as connection details and explains that `neo4j+s://` uses encrypted Bolt connectivity. [Aura connection guide](https://neo4j.com/docs/aura/getting-started/connect-instance/)

Neo4j’s graph query language is **Cypher**, not SQL or GraphQL. Cypher matches nodes and relationship patterns and can create, update, and retrieve graph data. The instructor demonstrated direct Cypher queries for checking node counts, relationship types, entity links, and connected neighborhoods, then showed a graph QA chain that can translate a natural-language question into a graph query. Inspect generated Cypher and enforce query permissions and result limits when this is exposed to users. [Cypher manual](https://neo4j.com/docs/cypher-manual/current/introduction/)

The class also distinguished vector metadata filters from graph properties. The terminology differs by database and API; in a property graph, nodes and relationships can carry properties used in filtering. A hybrid system may combine vector retrieval, property filters, graph traversal, or all three. Neo4j supports both graph queries and vector indexes, so choosing a graph store does not mean semantic vector search is impossible.

## Graph quality and maintenance

The notebook walkthrough inspected extracted nodes, relationships, isolated nodes, degree counts, and duplicate rates. The instructor used an average degree around three as a rough heuristic for the sample, but there is no universal “minimum graph degree” that makes a graph good. A graph can be dense and still encode poor or unsupported relations. Evaluate quality using domain-specific checks: entity resolution, relation correctness, provenance coverage, disconnected components, query answerability, and downstream task performance.

For changing corpora, the class discussed removing or pruning outdated graph facts, adding updated nodes and edges, and maintaining ontology versions. A safe update strategy needs source-to-fact provenance and a clear way to distinguish an obsolete fact from a newer conflicting fact. Deleting a node without checking shared relationships can remove valid evidence for other documents. The instructor recommended thinking about local graph regions during updates, but the correct scope depends on how entities and sources are connected.

The instructor also mentioned Graphiti as a project for incrementally updating a graph with new information. Treat that as a tool to evaluate for time-varying data, not a generic replacement for database migration, conflict handling, or data governance. See the [Graphiti project](https://github.com/getzep/graphiti).

## What's Next

The instructor planned to continue the Neo4j/LlamaIndex notebooks and spend more time on ontology construction, including how candidate schemas can be inferred and refined from document subsets. He also mentioned upcoming coverage of GraphRAG, adaptive RAG, and corrective RAG (CRAG), with vectorless approaches treated as a separate topic.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| How should a team begin designing an ontology? | Start with the existing/default schema as a baseline, test it on representative subsets, compare candidate schemas, and inspect recurring rules. The instructor advised an iterative process; one pass over a small sample is not a final schema. |
| How should the graph and ontology change as new data arrives? | The discussion covered pruning stale facts, adding graph updates, and versioning the ontology. Preserve provenance and review the impact of a change across connected entities; the session did not settle a complete migration strategy. |
| How are graph communities defined? | Communities are detected from graph structure and discussed as topic-like clusters. The instructor said the grouping should reflect themes in the corpus; no universal cluster size or threshold was offered. |
| How can I understand a large open-source repository efficiently? | Start from a concrete use case, then inspect the relevant implementation and documentation, rather than trying to read every file linearly. The instructor suggested using a coding assistant with documentation access as a way to explore. |
| Is AirLLM suitable for local analysis? | The instructor said it could be tried for local stock-analysis experiments and expressed a personal preference for another project. This was experience-based guidance, not a measured comparison or production recommendation. |
| Are graph filters the same as vector metadata filters? | Graph databases commonly expose node and relationship properties for filtering; vector APIs often call analogous constraints metadata filters. The underlying property data can be similar even though the terminology and query path differ. |
| Can new web-search results update the graph in real time? | The instructor described classifying whether new information belongs in a persistent graph before adding it. A changing graph still needs provenance, conflict handling, and an explicit retention/update policy. |
| Does the session’s LangChain workflow include a complete ontology? | No. The instructor said the notebook demonstrated basic graph extraction constraints; richer ontology design required separate analysis and was deferred. |
| How large should chunks be for legal or citation-sensitive documents? | The instructor recommended retaining a path back to the original source and suggested larger chunks for some cases. Chunk size remains task-dependent; measure citation accuracy, retrieval quality, and latency on the target documents. |

## Key Pointers to Remember

- GraphRAG is useful to evaluate when questions require connecting facts across documents or summarizing themes across a corpus.
- Graph communities are formed by graph community detection; they are not simply vector clusters.
- An ontology constrains extraction and graph construction; it is distinct from the instance graph.
- Entity deduplication needs context and provenance; string or embedding similarity alone can merge different entities.
- Keep source references on extracted facts so graph answers can be verified against original documents.
- Cypher is Neo4j’s graph query language; it is distinct from SQL and GraphQL.
- Treat the class’s graph-degree suggestion as a sample heuristic, not a universal quality threshold.

## Action Items After Class 38

- [ ] Sketch an ontology for a small, representative document set and validate entity types and relationship direction.
- [ ] Compare a local graph query with a corpus-wide question, preserving source provenance for every answer.
- [ ] Inspect extracted entities and relationships for duplicate aliases and unsupported edges before scaling ingestion.

---

*Notes compiled from the full Class 38 transcript and official GraphRAG and Neo4j documentation — “13 Dec Introduction to RAG part 4,” Production AI Engineering, Krish Naik Academy.*
