# Class 28: LangGraph in Practice — Workflows, Agents, Memory and Subgraphs
### Production AI / LLM Engineering | Krish Naik Academy

**Mentor:** Divesh Jadhwani<br>
**Duration:** 2hr 59min 44s | **Session:** Class 28 - 1 November 2026
**Recording:** [Course recording](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6ae7ffdf8b0d64559412b8d5)

---

## Quick Updates

This session used the instructor’s `d-hackmt/langgraph-life` repository, especially `08-end to end/everything_langchain_langgraph.ipynb` and its mock files under `08-end to end/data/`. The notebook contains eight examples; the transcript demonstrated examples 1–7. Dataset/evaluation work in example 8 was not reached. All company and ticket data in the examples are synthetic.

## LangChain, LangGraph and LangSmith recap

Divesh framed the tools as complementary: LCEL composes linear prompt/model/parser steps, LangGraph models explicit stateful workflow control, and LangSmith captures traces for inspection. A trace can show nested calls and latency; do not infer that tracing alone validates answer quality or makes an application safe.

## Example 1–2: Tracing and earnings summaries with LCEL

The notebook configures LangSmith tracing through environment variables and wraps each example in `@traceable` so internal model/agent calls appear beneath a parent run. Never commit actual API keys; the notebook uses placeholders and checks whether required configuration exists.

The earnings example loads mock quarterly reports, builds a prompt requiring two concise bullets, invokes `gpt-4.1-mini`, and parses text. `prompt | model | parser` composes the pipeline; `.batch()` applies the same chain to several reports. Tracing makes execution inspectable, while the prompt/output still need application-level validation.

```python
chain = prompt | model | parser

result = chain.invoke({"report": report_text})
results = chain.batch([{"report": report} for report in reports])
```

## Example 3: Expense policy assistant

A `create_agent` call uses a system prompt and no tools to answer questions against a supplied expense policy. The demo asks about a taxi ride, a parking ticket, and meal costs. This is a prompt-grounded example, not a secure approval system: a real policy workflow would need authoritative policy retrieval, validation, identity/role checks, and a human approval path for consequential decisions.

## Example 4: Technical-support triage with tools and memory

The support agent has two tools: a keyword-based local knowledge-base lookup and Exa public-web search. Tool docstrings describe their intended use; the system prompt tells the agent to check internal material first and use public search for standards or third-party documentation. The transcript shows the agent answering multiple turns under a shared thread ID.

```python
from langgraph.checkpoint.memory import InMemorySaver

support_memory = InMemorySaver()  # keeps messages in RAM; use a database saver in production

support_agent = create_agent(
    name="support_agent",
    model=MODEL_NAME,
    tools=[lookup_knowledge_base, search_web],
    checkpointer=support_memory,
    system_prompt=(
        "You are an expert technical support assistant for Northwind Cloud. "
        "Check the internal knowledge base first. Use web search only for public standards or third-party docs. "
        "Keep answers short and practical."
    ),
)
```

An in-memory checkpointer is reset when its process ends. The `thread_id` selects thread-scoped checkpoint state, but it does not authorize a user to access that thread. Durable applications need persistent storage and their own authentication/access-control checks ([LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)). The keyword lookup is intentionally simple and should not be mistaken for semantic retrieval.

## Example 5: Summarization middleware for long conversations

The example passes a long mock support conversation through an agent using `SummarizationMiddleware`. The notebook’s actual settings trigger summarization at roughly 1,000 tokens and preserve the last six messages verbatim:

```python
SummarizationMiddleware(
    model=MODEL_NAME,
    trigger=("tokens", 1000),
    keep=("messages", 6),
)
```

This is a configured threshold for this demonstration, not a universal model limit. Middleware manages the context sent through the agent; the summary can omit details, so critical identifiers or instructions may need structured storage and verification. The current official middleware reference describes summarization as reducing conversation history near token limits ([Summarization middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in#summarization)).

## Example 6: Researcher, writer and reviewer graph

A multi-agent workflow carries a topic, research notes, draft, reviewer feedback, and revision count through a `StateGraph`. The researcher uses Exa search, the writer creates a short release-note draft, and the reviewer returns a structured approval/feedback result. A conditional edge either ends the run or sends the work back to the writer. The agents are represented as graph nodes; the loop makes review explicit and observable.

```mermaid
flowchart LR
    S([START]) --> R[Researcher: gather sources]
    R --> W[Writer: draft release note]
    W --> V[Reviewer: approve or give feedback]
    V -->|approved| E([END])
    V -->|needs revision| W
```

The class demo used a release-note topic and a short draft constraint (under 200 words). The loop is not proof of correctness: production use needs source citations, bounded retries, stopping criteria, and checks for unsupported claims. A separate YouTube-to-blog story was an illustrative product concept, not the implemented pipeline in this notebook.

## Example 7: Ticket routing and subgraphs

The ticket example classifies synthetic customer-support issues into how-to, technical, or billing categories, creates a draft response, and routes billing work through a dedicated subgraph. The parent workflow handles classification/priority and invokes the billing graph as a node; the notebook also illustrates two ways to stream nested subgraph activity. LangSmith traces expose the nested run structure.

A live notebook-order issue caused a tool lookup error; rerunning the relevant cell after restoring the kernel state resolved the immediate demo. This is a reminder that notebook outputs depend on execution order and runtime state. The sample’s “refund” decision is generated demo logic; it is not a real authorization or payment action. Evaluation datasets and quality scoring appear in the repository notebook but were not covered in the transcript.

## What's Next

The instructor indicated that LangGraph would continue with more workflow patterns, then move toward human-in-the-loop flows, RAG, and multimodal use cases. Quality evaluation was present in the supplied end-to-end notebook but deferred from this live session.

## Live Q&A Highlights

| Question | Answer |
|---|---|
| Can a LangGraph system also use RAG? | Yes. Retrieval can be a tool or graph node; the class did not build a RAG variant here. |
| Where should retry logic live? | The response mentioned an LLM gateway, but retry policy can also live in middleware, a client, or explicit graph control. Match retry behavior to the failure type and bound attempts. |
| Why does the release-note team not use memory? | It handles a one-off topic in one workflow run; state carries the needed intermediate results. A checkpointer is useful when a conversation must resume across turns or interruptions. |
| Can a local model be traced with LangSmith? | The instructor distinguished LangSmith from Langfuse and noted that traces can be sent to a hosted service even when inference is local. Consider what prompts and outputs leave the machine; the exchange did not establish a self-hosted LangSmith setup. |
| How do I expose an agent over REST? | A REST service can wrap the agent, for example behind a FastAPI application. The class did not implement the endpoint or discuss auth/rate limits. |
| Is there a separate researcher tool? | In this demo, research is a graph role that calls the Exa search tool; “researcher” is not itself a built-in tool. |
| How are skills different from agents? | The question was deferred; no concrete distinction was taught in this session. |
| How could AI reduce organizational issues by 40%? | The prompt lacked enough context to design or measure a solution. The suggestion was to analyze incident data first and define the target and evaluation method. |
| What is one practical internal support design for reducing repeat issues? | A student described routing employees to an internal-doc RAG assistant, directing unresolved cases to tickets, and holding regular office hours. It was an experience shared in Q&A, not a measured result from the class. |
| What is the role of LLMs in humanoid robotics? | The answer emphasized computer vision/perception and real-time multimodal inputs; an LLM may support voice interaction but is not a substitute for control/perception systems. |
| Can one-off multi-agent work skip persistence? | Yes, if all needed information is in the active graph state and no resume or cross-turn continuity is required. Persistence is a design choice, not a mandatory property of every agent. |

## Key Pointers to Remember

- LCEL is convenient for prompt → model → parser pipelines; `.batch()` reuses the same chain across inputs.
- `@traceable` groups child calls for inspection; traces are diagnostic evidence, not output validation.
- A tool’s description and system prompt guide selection but do not enforce authorization.
- `InMemorySaver` is process-local; persistent checkpointers are needed for state that must survive restarts.
- `thread_id` identifies a conversation checkpoint; authorization must be implemented separately.
- Summarization reduces context size but can lose details; preserve critical facts explicitly.
- Multi-agent review loops need a stopping condition and bounded iterations.
- Subgraphs make reusable workflow boundaries; synthetic examples do not authorize real-world actions.
- The live class covered examples 1–7; the notebook’s evaluation example was deferred.

## Action Items After Class 28

- [ ] Run the earnings chain and compare `.invoke()` with `.batch()`.
- [ ] Inspect the mock expense policy and identify what a production approval workflow would still require.
- [ ] Run the support-agent example with two turns under the same configured thread ID; then restart the process and observe the in-memory limitation.
- [ ] Inspect the summarization output and verify that key support facts survive compression.
- [ ] Add a maximum revision count and source-grounding checks to the reviewer loop.
- [ ] Review both subgraph integration patterns and the nested streaming example.
- [ ] Treat example 8 (LangSmith dataset/evaluation) as follow-up material, not class coverage.

---

*Notes compiled from the full Class 28 transcript and the matching `everything_langchain_langgraph.ipynb` notebook and data files — “LangGraph in Practice,” Production AI Engineering, Krish Naik Academy.*
