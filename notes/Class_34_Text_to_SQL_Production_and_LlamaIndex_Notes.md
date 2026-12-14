# Class 34: Text-to-SQL Production Controls and LlamaIndex

**Date:** 3 December 2026<br>
**Instructor:** Yash Patil<br>
**Recording:** [Watch Class 34](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6b125420c7463c9a0ea2e0e4)<br>
**Duration:** 2 hr 2 min 11 sec<br>
**Scope:** Human approval before SQL execution; result-based Text-to-SQL evaluation; LlamaIndex query engines; schema retrieval; and column-value entity grounding.

## Quick Updates

- The session continued Class 33’s Text-to-SQL implementation and moved from a demo agent toward a safer, measurable design.
- Yash demonstrated LangGraph-backed approval interrupts, a 25-question evaluation set, and LlamaIndex query engines over the same Postgres data.
- The instructor’s linked repository includes both notebooks and calls out a critical limitation: packaged Text-to-SQL engines should use a read-only database role because a prompt is not a security boundary.

## Session map

```mermaid
flowchart TD
  Q[Natural-language question] --> T[Select relevant tables and values]
  T --> L[Generate SQL]
  L --> H{Human approval required?}
  H -->|Yes| A[Approve, edit, or reject]
  H -->|No / approved| G[Database role and SQL controls]
  A -->|Approved| G
  A -->|Edited| G
  A -->|Rejected| E[Return safe refusal]
  G --> X[Execute query]
  X --> R[Compare result with gold result]
  X --> N[Explain result in natural language]
```

Human review, database permissions, query validation, and evaluation solve different problems. Approval lets a reviewer inspect a proposed action. Database permissions constrain what any generated query can do. Evaluation checks whether answers meet known expectations. None substitutes for the others.

## Human approval in the agent loop

Yash added `HumanInTheLoopMiddleware` to the LangChain agent and configured an interrupt on the SQL execution tool. A checkpointer stores the state while execution is paused; the run resumes on the same thread after an approval decision. The instructor used `InMemorySaver` for the notebook demonstration. That is suitable for a short-lived demo, not durable review workflows: a production deployment needs persistent checkpoint storage, stable thread IDs, an approval UI, identity/authorization checks, and operational handling for abandoned or stale requests.

The approval screen should show enough context for an informed decision: the user’s question, proposed SQL, affected tables, a cost or row estimate where available, and why the request needs review. The reviewer should be able to approve, reject, or edit as the policy permits. Yash suggested gates for sensitive access, unusual business interpretations, or expensive queries. A universal interrupt can erase the self-service benefit, so define thresholds and policies based on risk.

Representative code from the linked instructor notebook:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

hitl_agent = create_agent(
    model,
    tools,
    system_prompt=SYSTEM_PROMPT,
    middleware=[HumanInTheLoopMiddleware(
        interrupt_on={"sql_run_query": True},
        description_prefix="SQL execution pending approval",
    )],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "demo-1"}}
# First stream pauses before sql_run_query executes.
# After review, resume with the same thread/config:
resume = Command(resume={"decisions": [{"type": "approve"}]})
```

The linked notebook continues by streaming the agent with `config`, reading the interrupt, then streaming `resume` against the same thread. Current LangChain documentation describes approval, editing, rejection, and human responses as possible decision types, depending on the configured policy. A real review flow must persist the checkpoint across process restarts; an in-memory notebook checkpoint does not provide that durability.

## Evaluate answers by executing both queries

The instructor introduced a fixed set of 25 natural-language questions paired with gold SQL in `evals/questions.jsonl`. The agent receives only the question. The evaluator runs both the agent’s executed query and the gold query against the same database, normalizes the result rows, and compares the result sets. This is more meaningful than comparing SQL strings because different SQL statements can produce the same correct answer.

The notebook reported 16 correct answers out of 25 (64%) for the demonstrated run. Treat that figure as a snapshot of the course’s specific model, schema, prompt, and evaluation set—not as a general Text-to-SQL benchmark. The instructor recommended using traces to investigate failed examples, then expanding diagnostics with task-specific measures. Results need careful normalization: set comparison can discard duplicate rows or ordering, and float rounding can hide meaningful differences. If ordering, multiplicity, null semantics, or exact formatting matter to the application, include those requirements in the metric or use a more appropriate comparison.

A compact excerpt from the linked notebook shows the core result comparison:

```python
def norm(rows):
    return {
        tuple(round(v, 2) if isinstance(v, float) else v for v in row)
        for row in rows
    }

want = norm(run_sql(item["gold_sql"]))
got = norm(run_sql(agent_executed_sql))
correct = got == want
```

The actual notebook obtains `agent_executed_sql` from the execution trace and wraps each question in a Langfuse span with its question ID and gold SQL metadata. The metadata should be access-controlled: even when SQL contains no credentials, query text and result rows may reveal sensitive business information.

## LlamaIndex query engines

Yash contrasted LangChain’s agent loop and custom tools with LlamaIndex’s composable query engines. The instructor project demonstrates three levels:

1. `NLSQLTableQueryEngine` for a fixed allow-list of tables.
2. `SQLTableRetrieverQueryEngine` to retrieve relevant table schemas for a question, using table names and contextual descriptions as the indexed text.
3. `NLSQLRetriever` composed with `RetrieverQueryEngine` when more control over the retrieval/synthesis pieces is needed.

The fixed-table baseline is concise:

```python
from llama_index.core.query_engine import NLSQLTableQueryEngine

query_engine = NLSQLTableQueryEngine(
    sql_database=sql_database,
    tables=["orders", "order_items", "products", "categories"],
    llm=llm,
)

response = query_engine.query(
    "Which product category generated the most revenue?"
)
```

The `tables` list is an allow-list for the example. When a schema is small and stable, selecting tables explicitly reduces irrelevant context. When the database grows, a table retriever can embed table names and short, meaningful descriptions, then return only the top relevant schemas at query time. The instructor’s notebook creates `SQLTableSchema` objects, maps them with `SQLTableNodeMapping`, indexes them in a `VectorStoreIndex`, and uses the index retriever in `SQLTableRetrieverQueryEngine`.

This retrieval layer reduces how much schema context reaches the model; it does not authorize SQL or make execution safe. The linked notebook explicitly separates the LlamaIndex variant and uses a database account with read-only permissions because the packaged engine executes model-generated SQL without the custom SQLGlot guard used by the LangChain notebook. The current repository’s setup and comments make the database role the final security boundary. Use a disposable or branched database for experiments, not an owner credential on production data.

### Entity grounding for column values

Schema names explain structure, but not necessarily the values that appear in rows. The instructor’s example asked for customers in the “US,” while the database stored “United States.” A model can generate syntactically valid SQL that returns no matches because it guessed the wrong label.

The LlamaIndex notebook addresses this with column-value retrievers. It reads distinct values from selected columns (for example, `customers.country` and `orders.status`), embeds those values, and retrieves likely matches during Text-to-SQL generation. This can ground aliases and domain-specific vocabulary. It does not require embedding every row. Select columns deliberately: high-cardinality names, identifiers, or sensitive fields can add cost, expose data, or retrieve noisy matches. Apply access controls and data-minimization rules before indexing values.

The code pattern from the instructor notebook is:

```python
COL_VALUE_COLUMNS = {"customers": ["country"], "orders": ["status"]}
cols_retrievers = {table: {} for table in TABLES}

for table, columns in COL_VALUE_COLUMNS.items():
    for column in columns:
        with engine.connect() as conn:
            values = conn.execute(
                text(f'SELECT DISTINCT "{column}" FROM public."{table}"')
            ).all()
        nodes = [TextNode(text=value[0]) for value in values]
        index = VectorStoreIndex(
            nodes,
            embed_model=OpenAIEmbedding(model="text-embedding-3-small"),
        )
        cols_retrievers[table][column] = index.as_retriever(
            similarity_top_k=3
        )
```

The notebook pre-creates an empty dictionary for every table because the query engine expects a `cols_retrievers` entry for each indexed table. The shown SQL identifier interpolation is safe only because `table` and `column` come from a fixed, trusted allow-list in code. Do not interpolate arbitrary user-provided identifiers into SQL.

## Compare the frameworks by control and responsibility

LangChain makes the tool and agent loop explicit: table discovery, schema selection, SQL checking, guard enforcement, query execution, repair feedback, optional human review, and telemetry are visible pieces that a team can change. LlamaIndex packages common patterns into query engines and retrieval objects, which can shorten implementation and help with schema selection and value grounding.

Those are different abstractions, not different security guarantees. The linked project’s LlamaIndex notebook explains that the packaged engine can execute destructive SQL if connected with owner credentials, so it replaces those credentials with a read-only role. If an application needs richer policy controls, add database-level permissions, limits, timeouts, validation, and approval around the engine. Do not assume an abstraction automatically provides the same safeguards as the custom LangChain guard.

## Live Q&A Highlights

| Question / topic | Key answer and follow-up |
|---|---|
| Is there a timeout in the notebook’s human-approval example? | No. The instructor said the example waits until the run is resumed. Production systems need explicit expiry, cancellation, escalation, and cleanup behavior. |
| Doesn’t human approval undermine natural-language self-service? | It can if applied to every query. Use approval for defined risk thresholds or privileged operations, and allow routine read-only queries to flow under policy. |
| How should the evaluation score improve? | Inspect failed traces and classify causes such as wrong table, join, filter, or result interpretation. Add task-specific metrics and improve the data/context or prompts based on evidence. |
| Should we compare generated SQL text to gold SQL? | No. Multiple queries may be semantically equivalent. The demonstrated evaluation executes both against the same database and compares normalized results. |
| What protects the LlamaIndex query engine from destructive SQL? | The linked project uses a database read-only role for that notebook. A prompt alone is not a security control; stronger SQL validation can be added as defense-in-depth. |
| What should be embedded for table retrieval? | Table names and useful descriptions/context, not entire table contents. At query time, retrieve only the most relevant table schemas. |
| How can the model handle values such as “US” versus “United States”? | Retrieve representative distinct values from selected columns and use them as entity-grounding context. Choose columns and values carefully to control privacy, cardinality, and cost. |

The session ended after the instructor opened a short doubt period; no additional substantive closing exchange is present in the available transcript. The table captures the technical questions asked during the lesson and its closing review.

## What's Next

The session completed the planned LlamaIndex Text-to-SQL walkthrough. Yash shared the whiteboard and code repository for further practice. The course recording list then moves to the next RAG session.

## Key Pointers to Remember

- Use persistent checkpoint storage and a stable thread ID when human approval must survive a restart.
- Define the approval policy around risk; provide reviewers with the question, SQL, affected tables, and useful cost context.
- Compare executed results with gold results rather than comparing SQL strings.
- Design result normalization to preserve the semantics that matter, including duplicates, ordering, nulls, and numeric precision.
- Retrieve relevant table schemas instead of sending an entire large schema to the model.
- Schema retrieval is not SQL authorization; enforce read-only access through the database role.
- Entity grounding addresses vocabulary mismatches with selected column values, but value indexing can create privacy and cardinality risks.

## Action Items After Class 34

- Add a persistent checkpointer, reviewer identity, approval UI, expiry, and rejection handling before using HITL beyond a notebook.
- Run the course evaluation set and inspect every failure category; expand the set with representative business questions and adversarial cases.
- Use result-set comparison only where unordered set semantics are correct; add checks for duplicates, order, nulls, and numeric tolerance as needed.
- Compare fixed-table and retriever-based LlamaIndex flows on schema selection, answer accuracy, latency, and cost.
- Use a read-only role and non-production data for all model-generated SQL; keep secrets out of prompts, traces, and published examples.
- Ground only selected, non-sensitive high-value columns and measure whether retrieval improves SQL execution accuracy.

## Sources and provenance

- Course recording and full transcript, 3 December 2026; reviewed through the end of the available recording.
- [Instructor’s Text-to-SQL repository](https://github.com/sourangshupal/text2sql-genai), especially `notebooks/01_langchain_sql_agent.ipynb`, `notebooks/02_llamaindex_text2sql.ipynb`, `evals/questions.jsonl`, and `scripts/schema.sql`. The repository’s README and LlamaIndex notebook describe the read-only database role as the security boundary.
- Course whiteboard: [Text-to-SQL implementation notes](https://www.tldraw.com/p/rx9EWha6m2PJGEtO9sA-8?d=v380.15075.4753.2176.page). The shared board could not be rendered for independent inspection in this notes pass; diagrams here summarize the transcript and linked notebooks.
- [LangChain human-in-the-loop documentation](https://docs.langchain.com/oss/python/langchain/human-in-the-loop), [LlamaIndex SQL table retrieval query engine API](https://developers.llamaindex.ai/python/framework-api-reference/query_engine/retriever/), and [SQLAlchemy connection pooling](https://docs.sqlalchemy.org/en/21/core/pooling.html). SQLAlchemy documents `pool_pre_ping` as a checkout-time liveness check; it does not retry a failed in-flight transaction.

**Code provenance:** example snippets are adapted from the linked instructor notebooks. The LlamaIndex value lookup uses only trusted table/column identifiers from an application-defined allow-list. No live credentials, database URLs, or raw transcript text are included.
