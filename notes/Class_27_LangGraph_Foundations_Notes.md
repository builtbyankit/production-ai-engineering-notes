# Class 27: LangGraph Foundations — State, Nodes, Edges and Memory
### Production AI / LLM Engineering | Krish Naik Academy

**Mentor:** Divesh Jadhwani<br>
**Duration:** 2hr 50min 34s | **Session:** Class 27 - 31 October 2026
**Recording:** [Course recording](https://learn.krishnaikacademy.com/web/courses/6a16f8935e281281cd6b1128?chapter=6ae6a9575d17666209692073)

---

## Quick Updates

The class shared a LangGraph slide deck and the `d-hackmt/langgraph-life` repository. The repository’s `01-langgraph-basics/1-simplegraph.ipynb` and `2-chatbot.ipynb` align with the graph and chatbot demonstrations. The related `04-workflows/3-Routing.ipynb` is a useful reference for the proposed LLM-routing exercise, but is not evidence that the live exercise was completed in this session.

## From chains to graphs

The class positioned LangChain expression language (LCEL) as a natural fit for a mostly linear sequence and LangGraph as a way to make branching, loops, and multi-step coordination explicit. A graph is made from shared **state**, **nodes** that do work and return updates, and **edges** that decide what runs next. A node can be an ordinary Python function; it does not have to be an LLM agent.

Divesh sketched teams such as researcher, report writer, reviewer, and mailer to motivate routing and agent coordination. These were architectural examples, not a fully implemented team in this session. LlamaIndex was discussed as useful for data-centric ingestion and retrieval, but tool choice depends on the application rather than a strict framework boundary.

## StateGraph, state updates and conditional routing

The first runnable pattern used a `TypedDict` schema with a single `graph_info` string. Three plain functions updated that value; a conditional function randomly selected cricket or badminton. The graph then ended. This separated graph mechanics from model behavior: the sport nodes were functions, not agents.

```python
from typing_extensions import TypedDict

class State(TypedDict):
    graph_info: str

def start_play(state: State):
    return {"graph_info": state["graph_info"] + " I am planning to play"}

def cricket(state: State):
    return {"graph_info": state["graph_info"] + " Cricket"}

def badminton(state: State):
    return {"graph_info": state["graph_info"] + " Badminton"}
```

```python
import random
from typing import Literal

def random_play(state: State) -> Literal["cricket", "badminton"]:
    if random.random() > 0.5:
        return "cricket"
    return "badminton"
```

The notebook connects `START → start_play`, routes from `start_play` using `random_play`, and connects both sport nodes to `END`; it compiles the builder before invoking it. LangGraph’s current Graph API documentation describes the same state/node/edge model, partial node updates, and compile-before-invoke/stream workflow ([Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)). `TypedDict` supplies a static dictionary shape; Python’s typing documentation says the schema is not runtime validation ([Python typing docs](https://docs.python.org/3/library/typing.html#typing.TypedDict)).

A state change is not automatic just because a key is declared. A node must return an update. By default, a key’s new value replaces its prior value; reducers define how to combine updates. This distinction is especially important for lists such as message history.

```mermaid
flowchart LR
    S([START]) --> P[start_play]
    P -->|random route| C[cricket]
    P -->|random route| B[badminton]
    C --> E([END])
    B --> E
```

## A minimal chatbot and message state

The second notebook defines a message list with `Annotated[list, add_messages]`, then has a `SuperBot` node call a `ChatOpenAI` model (`gpt-4.1-mini`, temperature 0). The graph is a single-node path from `START` to `END`, invoked with a user message. It also demonstrates `graph_builder.stream(...)` to observe updates as execution proceeds.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]

def superbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}
```

The `add_messages` reducer appends new messages and handles message IDs for updates; it is what gives this state key message-history behavior. `Annotated` alone does not capture or append messages. The live class also previewed checkpoint-backed continuity, but the simple chatbot notebook itself does not configure a checkpointer.

## Streaming, checkpoints and conversational continuity

The session introduced `MemorySaver`/in-memory checkpointing and a `thread_id` as the mechanism for resuming state across calls. A checkpointer stores graph state snapshots associated with a thread; it is different from the state schema itself. The official persistence guide distinguishes thread-scoped checkpoints from long-term cross-thread stores and states that an in-memory saver loses data when the process restarts ([Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)). Treat `thread_id` as a checkpoint namespace, not as user authentication or authorization.

The live API-key/model setup ran into configuration errors near the end. The class showed the intended pattern and prior output, but the current session did not resolve the key/model issue fully; do not treat the final live run as a clean verification. Never place secret key values in notes or notebooks.

## LLM routing: proposed next step

Divesh proposed replacing the random sport selector with a model-based classifier that returns one of the allowed routes. The goal is a controlled branch: ask the model to choose from known labels, then let graph control flow dispatch to the matching node. The instructor showed a generated sketch but did not successfully execute it during the class. The repository’s later `04-workflows/3-Routing.ipynb` uses Pydantic `Literal` output and conditional edges for a separate poem/story/joke router; it is related study material, not the exact cricket/badminton live exercise.

## Observability and development tools

The class compared LangSmith traces, which expose model and tool-call details, with graph visualization in Studio. These tools overlap in what they can show, and product capabilities change; the practical lesson was to inspect both a run’s operations and its control flow when debugging. The class also emphasized checking the shared deck and notebooks for graph patterns.

## What's Next

The next session was planned to continue LangGraph with streaming, memory, and practical workflow/agent examples. Human approval, retrieval-augmented generation, and multimodal topics were mentioned as later course material.

## Live Q&A Highlights

| Question | Answer |
|---|---|
| When should I use LangChain, LangGraph, or LlamaIndex? | As a rough guide: LCEL for a mostly linear chain, LangGraph for explicit branching/loops/orchestration, and LlamaIndex for data ingestion/retrieval-heavy work. It is a heuristic, not a hard boundary. |
| Are the cricket and badminton nodes agents? | No. They are ordinary Python functions used to demonstrate graph nodes and routing. |
| Does state update itself after a node runs? | No. Nodes return updates; reducers determine whether each value is replaced or combined. |
| Is graph state the same as long-term memory? | No. State is the data carried through a graph run. A checkpointer can persist snapshots across calls; a separate store can hold cross-thread data. |
| Can agent teams be built as tools or subagents? | Both patterns are possible. Choose based on capability boundaries and context needs; the class did not establish one universal rule. |
| What happens to chat context as the conversation grows? | A simple message list grows unless the application manages it. Trimming or summarizing can control context, with a tradeoff in retained detail. |
| What does `thread_id` do? | It identifies which checkpointed conversation/run state to continue. It is not an access-control mechanism. |
| How does a failed tool call recover? | The discussion suggested surfacing errors and retrying with structured inputs, but did not build a complete recovery policy. Retries should be bounded and error-aware. |
| Is LangGraph equivalent to AWS Bedrock AgentCore? | The discussion treated them as different types of offerings; LangGraph is a graph-orchestration framework, while AgentCore is an AWS managed platform. The class did not provide a feature-by-feature comparison. |
| Can DSPy or loop engineering be combined with LangGraph? | Yes, they can be composed; the class did not demonstrate a specific integration. |
| What voice-agent model/hosting option should I choose? | No definitive recommendation was given. Local models and hosted GPU providers were mentioned as options, with no measured cost comparison. |
| Does a ChatGPT subscription pay for API calls through Spring AI? | No; API usage is billed separately from a chat subscription. The specific Spring AI setup was not resolved in class. |
| Where can I find the agent design patterns? | The instructor pointed students to the shared slide deck, repository, and documentation. |
| Does the course include production RAG, such as reranking and semantic chunking? | Yes. Divesh said a later production RAG module would cover retrieval improvements and document grading; it was not part of this LangGraph class. |
| Can I use the LangChain/LangGraph documentation assistant? | Yes. Divesh confirmed the documentation has an interactive AI chat feature. |
| Will the course cover ADK or AG-UI? | Divesh was unsure whether AG-UI was in the syllabus and suggested requesting it; it was not taught in this session. |
| Can you replay the streaming section? | The instructor said he would begin the following class with streaming again. |
| Does a chat subscription cover API usage in Spring AI? | No. API usage needs separate API billing. The quoted $5 estimate was informal and may change; the exact Spring AI/Grok integration was not verified in class. |

## Key Pointers to Remember

- A graph is explicit state plus node functions plus fixed or conditional edges.
- Nodes return partial updates; they do not mutate every state key automatically.
- Use reducers such as `add_messages` when updates should accumulate or merge.
- `TypedDict` documents the expected dictionary shape but does not validate values at runtime.
- A compiled graph can be invoked or streamed; adding a checkpointer enables thread-scoped persistence.
- An in-memory checkpointer is a learning/demo choice, not durable storage.
- A route node need not be an LLM; begin with deterministic routing when that meets the requirement.

## Action Items After Class 27

- [ ] Read `01-langgraph-basics/1-simplegraph.ipynb` and trace each state update and conditional edge.
- [ ] Run `2-chatbot.ipynb` with a valid local environment configuration; keep secrets out of source control.
- [ ] Extend the sport router to use a constrained LLM route and test invalid/ambiguous outputs.
- [ ] Review `04-workflows/3-Routing.ipynb` as a related structured-output example.

---

*Notes compiled from the full Class 27 transcript and the matching LangGraph notebooks and course materials — “LangGraph Foundations,” Production AI Engineering, Krish Naik Academy.*
