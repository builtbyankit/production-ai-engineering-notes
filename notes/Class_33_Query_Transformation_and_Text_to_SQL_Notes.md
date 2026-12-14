# Class 33: Query Transformation and Text-to-SQL Foundations

**Date:** 28 November 2026<br>
**Instructor:** Yash Patil<br>
**Recording:** [Watch Class 33](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b0b70b9a87b3066ae731dc1)<br>
**Duration:** 3 hr 25 min 14 sec<br>
**Scope:** Text-to-text query transformation patterns; metadata-aware routing and filtering; hypothetical-answer retrieval; and the first half of a guarded Text-to-SQL agent.

## Quick Updates

- Yash covered the session for Paul and shared the course notebook repository, which contains query-transformation examples and the LangChain Text-to-SQL project.
- The session was split between improving retrieval inputs and translating natural-language questions into SQL for structured data.
- The Text-to-SQL walkthrough began the production controls: inspect database structure, parse generated SQL, reject unsafe statements, cap returned rows, and run the guard inside the query-execution tool.

## Session map

```mermaid
flowchart LR
  U[User question and conversation context] --> T[Choose a query transformation]
  T --> R[Retrieve from relevant indexes or filtered metadata]
  R --> C[Grounded context]
  C --> G[Generate an answer]
  U --> S[Text-to-SQL agent]
  S --> I[Inspect tables and relevant schemas]
  I --> V[Review and validate SQL]
  V --> X[Execute through a guarded read-only path]
  X --> A[Natural-language answer]
```

Query transformation changes the retrieval request or selects where to look. It does not change the indexed source data. Text-to-SQL addresses a different route: it translates a natural-language question into a database query, so the generated query needs stronger execution controls than a normal retrieval prompt.

## Why transform a query?

A basic RAG path embeds a user query, retrieves the nearest chunks, and sends those chunks plus the original question to a language model. This can fail when a query is underspecified, depends on earlier turns, contains several information needs, or uses language that does not match the indexed documents. Yash framed query transformation as preparing a better retrieval request before search.

The transformation itself is another model or decision step. It adds latency and cost, and it can introduce incorrect assumptions. Evaluate whether it improves retrieval and final answers on a representative set. Keep the original question and transformed form available for tracing and debugging. Query enhancement is not a prompt-injection defense; authorization and safety checks belong in separate controls.

### Query rewriting and contextual enhancement

Rewriting makes an underspecified question more explicit. If a user asks “What is it?” after several turns, a rewriter can use the conversation history to resolve the referent before search. The instructor also showed adding a user profile or skill level so that a broad question such as “What are the best practices?” gets a more useful search phrasing.

The rewriter should receive only the context needed for the task: relevant conversation turns, a compact history summary, and profile attributes that the user has supplied or that the application is permitted to use. A rewrite can incorrectly infer intent or expose profile data if that context is passed indiscriminately. For important requests, compare retrieval from the original and rewritten query, or ask a clarification question when the ambiguity cannot be resolved safely.

### Step-back prompting

A step-back query asks for broader background that can help answer the original, narrower question. The class contrasted “add specific retrieval terms” with “zoom out to the broader concept.” For example, a question about climate-change effects can be paired with a query about how climate change affects ecosystems and natural systems.

This can surface background evidence the narrow wording misses. Keep the original question in the final-answer prompt and treat step-back results as supplementary context; otherwise the answer may drift to the broader topic.

### Query decomposition and multi-query generation

Decomposition splits a compound question into distinct subquestions, retrieves evidence for each, then combines the results. Yash illustrated this with separate climate questions about biodiversity, weather and natural disasters, oceans and freshwater, and soil. Each subquestion should cover a different information need; duplicate subquestions waste calls and context.

Multi-query generation instead asks the same question with different wording. The goal is to retrieve equivalent evidence through alternate phrasing, then deduplicate and combine results. This is not the same as decomposition, which seeks evidence for different aspects. Run independent retrieval calls concurrently only when the retriever and downstream aggregation support it, and preserve provenance so a combined answer can be traced to its source chunks.

The instructor referred to sequential and multi-step questions too: a later question may depend on an answer from an earlier one. In that case, represent the dependency explicitly; do not treat sequential reasoning as a list of independent rewrites.

### Routing and metadata filters

A router selects the most relevant source or index for a question. The class’s student-advising example used separate sources for course, mentor, and exam information. A route narrows where retrieval occurs; it does not itself retrieve the answer. The route should be checked against available sources, and a no-match or low-confidence outcome should have a defined fallback.

Metadata translation extracts filters from natural language, such as topic, publication year, price, or category. A vector store can apply those filters before or during similarity search, reducing irrelevant candidates. This only works when the metadata was populated consistently during ingestion and the filter values exist in the store’s actual schema. The instructor’s example of “after 2020” and a topic filter assumes those fields have been indexed and that the natural-language condition has been mapped correctly.

Query compression removes filler wording while retaining the user’s search intent and essential terms. The class demonstrated keeping recent conversation context so that a short follow-up can retain its topic. Compression should be validated against retrieval quality; shorter prompts are not automatically better.

### Hypothetical document embeddings

The instructor described generating one or more possible answers to a question, embedding those hypothetical answers alongside or instead of the query, and retrieving documents that are semantically closer to answer-shaped text. This is often called HyDE (Hypothetical Document Embeddings). The generated answer is a retrieval aid, not evidence. It may be wrong or unrelated to the corpus, so the final answer must still be grounded in retrieved source documents. Yash favored trying this for research-heavy material and warned it can misdirect other applications.

## Text-to-SQL: convert, validate, execute, explain

Natural-language-to-SQL is not just string conversion. A useful flow must provide enough schema context, validate what the model proposes, execute with constrained database access, and explain the result. The class used an e-commerce Postgres database and demonstrated tools for listing tables, retrieving schema and sample rows, checking SQL, and executing SQL through a deterministic guard.

The linked instructor project now records an important security boundary: prompts and SQL parsers are defense-in-depth, while the database role must enforce read-only permissions. Do not connect an agent to a production owner account. The linked repository’s current setup recommends a separate read-only role and a development database branch.

### Parse SQL and reject unsafe shapes

The LangChain notebook parses statements with SQLGlot and inspects the syntax tree. It requires one statement, allows only a `SELECT`, rejects destructive or privilege-changing operations, blocks access to internal catalogs, and adds a row limit. Parsing provides a structured way to inspect the query; it does not replace database permissions, query timeouts, cost limits, or review of the SQL dialect and functions allowed by the application.

A representative excerpt from the instructor’s notebook:

```python
from sqlglot import exp, parse as sqlglot_parse

ROW_CAP = 100


def guard(query: str) -> str:
    statements = [s for s in sqlglot_parse(query, dialect="postgres")]
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Refused: expected exactly one SQL statement.")

    stmt = statements[0]
    if not isinstance(stmt, exp.Select):
        raise ValueError(
            f"Refused: only SELECT queries are allowed, got {stmt.key.upper()}."
        )

    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Drop,
                 exp.TruncateTable, exp.Alter, exp.Create, exp.Grant,
                 exp.Revoke, exp.Merge)
    for node in stmt.walk():
        if isinstance(node, forbidden):
            raise ValueError("Refused: query contains a forbidden operation.")
        if isinstance(node, exp.Table) and node.db.lower() in (
            "pg_catalog", "information_schema"
        ):
            raise ValueError("Refused: catalog access is not permitted.")

    # Do not truncate a scalar aggregate to a partial input set.
    has_agg = stmt.find(exp.AggFunc) is not None
    has_group = stmt.find(exp.Group) is not None
    if not stmt.args.get("limit") and (has_group or not has_agg):
        stmt = stmt.limit(ROW_CAP)
    return stmt.sql(dialect="postgres")
```

This is the notebook’s guard logic. In the project’s executor, the guard runs immediately before execution. A separate LLM query checker can suggest repairs for common SQL mistakes, but it is advisory; deterministic code and database permissions remain authoritative.

### Tool boundaries and observability

The agent first discovers tables, then asks only for schemas relevant to the question. The query checker and guarded executor are separate tools, and the executor calls the guard itself so the model cannot bypass validation by skipping a prior tool. Errors can be returned to the agent as feedback for a bounded correction attempt; do not allow unbounded retries or use the agent’s self-assessment as proof that a query is safe.

Yash also showed Langfuse tracing for model calls, tool inputs and outputs, latency, and cost. Traces help diagnose incorrect table selection and SQL generation. Redact secrets and sensitive row data before recording telemetry, and define retention and access controls for production traces.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| Does the LLM need the whole RAG corpus to rewrite a query? | No. The rewrite can use the question, conversation history, and permitted user context. The corpus itself is not changed by rewriting. |
| Is query rewriting always a separate model call? | The instructor said it often is, while noting that the architecture depends on the use case. A lightweight model or a gate can reduce the cost of rewriting every request. |
| How do routing and metadata filtering differ from agentic RAG? | Routing chooses a source; metadata filtering constrains retrieval. Agentic RAG is a broader orchestration pattern that may control retrieval, tools, and answer generation. |
| Can several transformation methods be combined? | Yes, but combine selectively and evaluate the whole flow. Mandatory routing/filtering and optional rewriting should be chosen based on the application’s measured failure modes. |
| What is the cost and latency tradeoff? | A transformation adds work, so Yash recommended considering smaller models or a decision model before a large general model. The session did not establish a reliable price or latency benchmark. |
| Why were transformations absent from the instructor’s earlier demo project? | Yash said that project was an intermediate example; a more advanced enterprise RAG project included query transformations. |
| Where are Python static methods useful in AI projects? | Yash described them as a general object-oriented programming tool for helper or utility functions, not an AI-specific feature. |
| Can subqueries run in parallel? | Yes, independent retrieval calls can use Python async/concurrency patterns. Preserve the dependency order when a later subquestion needs an earlier answer. |

## What's Next

Continue the Text-to-SQL implementation with production controls, evaluation, human approval, and a LlamaIndex query-engine version. The instructor deferred the human-in-the-loop and evaluation walkthrough to the next session.

## Key Pointers to Remember

- Transform a query to address a measured retrieval problem; keep the original question for grounding.
- Multi-query retrieval seeks alternate phrasings of the same need; decomposition retrieves evidence for distinct needs.
- Routes and metadata filters depend on accurate source inventories and metadata.
- Hypothetical answers are retrieval hints, not authoritative facts.
- Put the SQL parser guard inside the executor, and enforce read-only access at the database role.
- Review only the relevant table schemas and keep tool retries bounded.
- Instrument the flow, but redact credentials and sensitive result data from traces.

## Action Items After Class 33

- Compare original-query retrieval with rewrite, step-back, and multi-query variants on a small labeled set.
- Check that each metadata filter maps to a real, populated field and has a defined no-match behavior.
- Review the linked LangChain notebook’s complete SQLGlot guard and test it against the target Postgres dialect.
- Configure a read-only database role and test the agent against a non-production database.
- Inspect traces for wrong table selection, failed SQL, excessive retries, latency, and sensitive data exposure.

## Sources and provenance

- Course recording and full transcript, 28 November 2026; reviewed through the closing doubt session.
- [Instructor’s Text-to-SQL repository](https://github.com/sourangshupal/text2sql-genai), especially `notebooks/01_langchain_sql_agent.ipynb`, `notebooks/02_llamaindex_text2sql.ipynb`, `scripts/schema.sql`, and `README.md`. The README explains that the database role—not the prompt—is the security boundary.
- Course whiteboard: [Query transformation notes](https://www.tldraw.com/p/rx9EWha6m2PJGEtO9sA-8?d=v-2390.-3534.7572.5344.page). The shared board could not be rendered for independent inspection during this notes pass; diagrams here summarize the transcript and are not a transcription of that board.
- [LangChain human-in-the-loop middleware](https://docs.langchain.com/oss/python/langchain/human-in-the-loop), [SQLGlot project and parser](https://github.com/tobymao/sqlglot), and [SQLAlchemy connection pooling](https://docs.sqlalchemy.org/en/21/core/pooling.html). SQLAlchemy’s `pool_pre_ping` checks connection liveness at checkout; it does not recover a transaction that fails mid-operation.

**Code provenance:** the SQLGlot guard excerpt is adapted from the linked LangChain notebook, including its aggregate-aware row-cap logic. No credentials or raw transcript text are included.
