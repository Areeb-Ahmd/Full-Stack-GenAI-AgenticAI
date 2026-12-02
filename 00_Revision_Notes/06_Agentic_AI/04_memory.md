# Module 06 — Agentic AI: Memory Management (LangGraph & LangMem)

## 1. Overview & Source Map

Large Language Models are inherently **stateless**—every API call is evaluated in isolation unless prior context is explicitly injected. **Memory management** turns a stateless LLM into a stateful, personalized agent by decoupling **what we store** from **what we send in the active prompt**, and by separating two orthogonal axes:

- **Scope:** **Short-Term Memory** (`thread_id`-scoped conversation/workflow state via a LangGraph `Checkpointer`) vs. **Long-Term Memory** (`user_id` / namespace-scoped facts, preferences, episodes, and procedures shared *across* threads via a LangGraph `BaseStore` or database).
- **Durability:** Ephemeral in-process storage (`InMemorySaver`, `InMemoryStore`) vs. restart-safe persistent backends (`SqliteSaver`, custom SQLite, `AsyncPostgresSaver`, `AsyncPostgresStore`).

### Primary Sources Read (315 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [06_memory_in_langgraph.ipynb](../../06_Agentic_AI/04_memory/06_memory_in_langgraph.ipynb) | 47 (22 / 25) | Dual-memory intro: `InMemorySaver` + `InMemoryStore`, `Runtime[Context]`, `"Remember:"` trigger, cross-thread sharing, multi-tenant tuple namespaces `("users", user_id, "memories")`, and direct store inspection |
| 2 | [07_memory_management.ipynb](../../06_Agentic_AI/04_memory/07_memory_management.ipynb) | 132 (27 / 105) | Full progression: naive unbounded buffer → sliding window (`MAX_CONTEXT_MESSAGES=6`) → Summary Buffer (`M1–M16` trace) → conversational RAG (`FAISS` + `SentenceTransformer` and `RAGAssistant` with query rewriting + `ConversationMemory`) → LangGraph `InMemorySaver` + vector `InMemoryStore` + `create_memory_store_manager` → persistent `SqliteSaver` + custom `SQLiteLongTermMemory` + SQLite inspector (`get_state_history`, `checkpointer.list`) → LangMem taxonomy |
| 3 | [08_LangMem_End_to_End.ipynb](../../06_Agentic_AI/04_memory/08_LangMem_End_to_End.ipynb) | 90 (55 / 35) | Production-oriented LangMem (`langmem==0.0.30`): `create_memory_manager` (semantic `ProjectFact`/`UserPreference`/`Relationship`, single-object `UserProfile`, episodic `Episode`), `create_memory_store_manager` (dynamic `("{org_id}", "{user_id}")` namespaces, async `ainvoke`/`asearch`, `default`/`default_factory`), hot-path `create_manage_memory_tool` & `create_search_memory_tool` (`content_and_artifact`), background `ReflectionExecutor` + `@entrypoint`, `SummarizationNode` & `summarize_messages`, procedural `create_prompt_optimizer` (`gradient`/`metaprompt`/`prompt_memory`) & `create_multi_prompt_optimizer`, hybrid enterprise copilot, 10-dimension memory evaluation, and `AsyncPostgresStore`/`AsyncPostgresSaver` template |
| 4 | [09_memory_managment_langgraph_raw.ipynb](../../06_Agentic_AI/04_memory/09_memory_managment_langgraph_raw.ipynb) | 46 (41 / 5) | Framework-independent plain-Python memory, scope vs. durability semantics, custom SQLite + JSON-embedding cosine search, manual `MemoryState` without a checkpointer, pure-LangGraph `Store` + structured `ExtractedMemories` without LangMem, and LangGraph vs. LangMem responsibility split |

- **Runtime DB Artifacts Skipped:** `checkpoints.db`, `checkpoints.db-shm`, `checkpoints.db-wal`, `long_term_memory.db` (generated when running `07_memory_management.ipynb` and `09_memory_managment_langgraph_raw.ipynb`).

### Matching `Notes/` Folders Checked
- None (no dedicated `Notes/Day - X` folder maps to this submodule).

---

## 2. Conceptual Deep Dive

### Architecture & Execution Flows

```text
  [A] DUAL-TIER LANGGRAPH + LANGMEM ARCHITECTURE
  ──────────────────────────────────────────────
                    USER (org_id, user_id, thread_id)
                                   │
                ┌──────────────────┴──────────────────┐
                ▼ (Short-Term / Thread)               ▼ (Long-Term / Cross-Thread)
        Checkpointer (thread_id)             BaseStore + Vector Index (namespace)
     (InMemory / Sqlite / Postgres)           ("enterprise", org_id, user_id, ...)
                │                                     ▲                │
        [Optional: SummarizationNode]                 │                │
                │                                     │                ▼
                └──────────────► USER-FACING AGENT / CHATBOT ◄─────────┘
                                      │           │
                         ┌────────────┘           └────────────┐
                         ▼ (Hot Path)                          ▼ (Post-Turn / Background)
         search_memory / manage_memory tools      create_memory_store_manager + ReflectionExecutor
             + RAG / business tools                (OR custom extract_memories() -> store.put())
                         │                                     │
                         └──────────────► BaseStore ◄──────────┘

        [Offline Procedural Learning]
        Trajectories + Feedback ──► create_prompt_optimizer() ──► Candidate System Prompt

  [B] SUMMARY BUFFER COMPRESSION (M1–M16 TRACE, MAX_RECENT_MESSAGES = 6)
  ──────────────────────────────────────────────────────────────────────
  full_history: [ M1..M10 | M11..M16 ]  (complete audit log)
                   │          │
                   ▼          ▼
             LLM Summary    memory (latest 6 raw messages)
                   │          │
                   └────┬─────┘
                        ▼
           SystemMessage(Summary) + *memory ──► LLM
```

### 1. The 4 Core Memory Pillars & Scope vs. Durability Matrix (`06`, `07`, `09`)
| Pillar / Backend | Scope (`thread_id` vs. `user_id`) | Survives Restart? | Role |
| :--- | :--- | :---: | :--- |
| **`InMemorySaver`** | Short-Term (single `thread_id`) | No | Dev checkpointer for thread `MessagesState` |
| **`SqliteSaver`** | Short-Term (single `thread_id`) | **Yes** | Lightweight local/demo persistent checkpointer (`checkpoints.db`) |
| **`AsyncPostgresSaver`** | Short-Term (single `thread_id`) | **Yes** | Production multi-user persistent checkpointer |
| **`InMemoryStore`** | Long-Term (cross-thread `user_id`/namespace) | No | Dev cross-thread store (supports vector `index={...}`) |
| **`SQLiteLongTermMemory`** | Long-Term (cross-thread `user_id`) | **Yes** | Custom local SQLite table (`memories`) with optional JSON embeddings |
| **`AsyncPostgresStore`** | Long-Term (cross-thread `user_id`/namespace) | **Yes** | Production persistent cross-thread store + semantic search |

> **Key Rule (`09` §§3, 5):** **Persistent $\neq$ Long-Term Memory.** Saving `thread_1` in `PostgresSaver` for 2 years makes it durable, yet it remains *short-term / thread-scoped* memory (like a meeting notebook for Meeting #1). Conversely, `InMemoryStore` is *long-term by scope* (shared across `thread_1`, `thread_2`, `thread_3` for `user_id`) even though it is lost on restart. Similarly, summarizing a thread does **not** make it long-term memory until durable facts are extracted into a user-scoped Store/DB.

### 2. Short-Term Context Window Strategies (`07`, `08`)
| Strategy | Mechanism | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Unbounded Buffer** | Append every message to `memory = []`; pass all to LLM | Simple; zero information loss initially | Quadratic token growth, higher latency/cost, hits `ContextWindowExceededError` |
| **Sliding Window** | Keep `full_history`, send only `memory[-MAX_CONTEXT_MESSAGES:]` (e.g., last 6) | Strictly bounded tokens; zero extra LLM calls | Permanently drops early facts (e.g., user's name in `M1` is forgotten by `M7`) |
| **Summary Buffer (`ConversationMemory`)** | Keep latest $N$ raw messages + merge older slices `[:-N]` into a running LLM summary | Retains key facts indefinitely within a fixed token budget | Extra LLM call whenever `len(memory) > N` |
| **LangMem `SummarizationNode` / `summarize_messages`** | Token-budgeted (`max_tokens`, `max_tokens_before_summary`, `max_summary_tokens`) running summary stored in `state["context"]["running_summary"]` | Native LangGraph node; token-aware rather than message-count-only | Requires dedicated `SummaryState` + `LLMInputState` keys |
| **Conversational RAG Query Rewriting (`RAGAssistant`)** | Rewrite ambiguous follow-up (e.g., *"Which museum in that city..."*) into a standalone query using summary + recent turns before vector retrieval | Fixes pronoun/context loss during document retrieval | Adds one fast rewrite LLM call per turn |

### 3. LangMem Cognitive Taxonomy & Formation Paths (`07` §9; `08` Parts A–G)
| Memory Type | Question Answered | LangMem Pattern / Schema |
| :--- | :--- | :--- |
| **Semantic (Collection)** | *What durable facts/preferences/relationships do we know?* | `create_memory_manager` / `create_memory_store_manager` with `schemas=[ProjectFact, UserPreference, Relationship]` and `enable_inserts=True, enable_updates=True, enable_deletes=True` |
| **Semantic (Profile)** | *What is the single compact current-state user profile?* | `schemas=[UserProfile]` with `enable_inserts=False, enable_deletes=False` + static `default=` or dynamic `default_factory(config)` |
| **Episodic** | *What worked in a past problem-solving interaction?* | `schemas=[Episode]` (`observation`, `thoughts`, `action`, `result`) — captures diagnostic insight + verified outcome |
| **Procedural** | *How should the agent behave / follow rules?* | `create_prompt_optimizer(llm, kind="gradient" \| "metaprompt" \| "prompt_memory")` or `create_multi_prompt_optimizer()` from `(messages, feedback)` trajectories |

- **Hot Path vs. Background ("Subconscious") Memory Formation:**
  - **Hot Path:** Give the user-facing agent `create_manage_memory_tool()` (`actions_permitted=("create", "update", "delete")`, optional Pydantic `schema=ArchitectureDecision`) and `create_search_memory_tool()` (`query`, `limit`, `offset`, `filter`, optional `response_format="content_and_artifact"`). The agent consciously decides when to search or save mid-turn.
  - **Background / Subconscious:** Offload extraction from the response critical path via `create_memory_store_manager()` + `ReflectionExecutor(manager, store=store)` inside `@entrypoint(store=store)`. Supports **debouncing** via `after_seconds` (cancels/reschedules redundant extractions across rapid chat messages).
  - **Enterprise Hybrid Pattern (`08` Part H):** Combine **Checkpointer** (short-term) + **Hot-Path tools** (conscious recall/save) + **Background `create_memory_store_manager`** (catches durable facts the agent didn't explicitly write).

### 4. Trade-off Table: LangMem vs. Pure LangGraph Custom Memory (`09` §§8–9)
| Dimension | LangGraph + LangMem | Pure LangGraph (`Store` + Custom Code) |
| :--- | :--- | :--- |
| **Orchestration & Storage** | LangGraph (`StateGraph`, `MessagesState`, `Checkpointer`, `BaseStore`) | LangGraph (`StateGraph`, `MessagesState`, `Checkpointer`, `BaseStore`) |
| **Extraction & Reconciliation** | `create_memory_store_manager()` — built-in **insert → reconcile → update/delete** | Custom `model.with_structured_output(ExtractedMemories)` + manual `store.put()` / `store.search()` |
| **Contradiction Handling** | Automatically updates/replaces stale facts (e.g., `900 ms` → `650 ms` SLO) | Requires you to build custom dedup & conflict-resolution logic |
| **Code & Control** | Less boilerplate; includes `ReflectionExecutor`, `SummarizationNode`, prompt optimizers | Full low-level control over prompts, SQL schemas, and extraction triggers |

### 5. Production Memory Evaluation Dimensions (`08` §26)
Evaluate the memory subsystem independently from answer quality across 10 dimensions: **Extraction precision**, **Extraction recall**, **Contradiction handling**, **Retrieval recall (Top-K)**, **Namespace isolation (zero cross-tenant leakage)**, **Freshness**, **Deletion/forget compliance**, **Sensitive-data safety (no secrets/PII)**, **Latency (p50/p95)**, and **Token cost**.

---

## 3. Core Implementation Patterns

### Pattern 1: Dual Memory in LangGraph (`InMemorySaver` + `InMemoryStore` + `Runtime[Context]`) (`06_memory_in_langgraph.ipynb`)
```python
import uuid
from dataclasses import dataclass
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

model = init_chat_model("google_genai:gemini-3.1-flash-lite", temperature=0)
checkpointer = InMemorySaver()  # Short-term: scoped per thread_id
store = InMemoryStore()         # Long-term: scoped per user_id namespace


@dataclass
class Context:
    user_id: str


def assistant_node(state: MessagesState, runtime: Runtime[Context]):
    user_id = runtime.context.user_id
    namespace = ("users", user_id, "memories")  # Multi-tenant isolation tuple
    user_message = state["messages"][-1].content

    if user_message.lower().startswith("remember:"):
        fact = user_message[len("remember:"):].strip()
        runtime.store.put(namespace, str(uuid.uuid4()), {"data": fact})

    memories = runtime.store.search(namespace)
    memory_text = "\n".join(m.value["data"] for m in memories) or "No saved memories."

    system_prompt = f"You are a helpful assistant.\n\nLong-term memories:\n{memory_text}"
    response = model.invoke([{"role": "system", "content": system_prompt}, *state["messages"]])
    return {"messages": [response]}


builder = StateGraph(MessagesState, context_schema=Context)
builder.add_node("assistant", assistant_node)
builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)

graph = builder.compile(checkpointer=checkpointer, store=store)

# Invoke: thread_id -> checkpointer; context -> Runtime[Context] for long-term store
result = graph.invoke(
    {"messages": [{"role": "user", "content": "Remember: my favorite language is Python."}]},
    config={"configurable": {"thread_id": "thread_1"}},
    context=Context(user_id="areeb_123"),
)
```

### Pattern 2: Short-Term Context Compression — LangMem `SummarizationNode` vs. Custom Summary Buffer (`07` §6; `08` §17)
```python
from typing import Any, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langmem.short_term import SummarizationNode, summarize_messages

# Cap summary output tokens so the running summary stays compact
summarization_model = llm.bind(max_tokens=220)


class SummaryState(MessagesState):
    context: dict[str, Any]  # Stores running_summary metadata across turns


class LLMInputState(TypedDict):
    summarized_messages: list[AnyMessage]  # Output key produced by SummarizationNode
    context: dict[str, Any]


summarization_node = SummarizationNode(
    model=summarization_model,
    max_tokens=700,
    max_tokens_before_summary=500,  # Trigger compression once thread exceeds 500 tokens
    max_summary_tokens=220,
)


def call_model_with_summary(state: LLMInputState):
    response = llm.invoke(state["summarized_messages"])
    return {"messages": [response]}


summary_builder = StateGraph(SummaryState)
summary_builder.add_node("summarize", summarization_node)
summary_builder.add_node("model", call_model_with_summary)
summary_builder.add_edge(START, "summarize")
summary_builder.add_edge("summarize", "model")
summary_graph = summary_builder.compile(checkpointer=InMemorySaver())

# Direct standalone API (outside a graph):
# summary_result = summarize_messages(
#     messages, running_summary=None, model=summarization_model,
#     max_tokens=700, max_tokens_before_summary=500, max_summary_tokens=220,
# )
```

### Pattern 3: Persistent Dual SQLite Memory (`SqliteSaver` + Custom `SQLiteLongTermMemory`) (`07_memory_management.ipynb` §8)
```python
import sqlite3
import uuid
from typing import List
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

model = init_chat_model("google_genai:gemini-3.1-flash-lite", temperature=0)

# check_same_thread=False prevents SQLite thread-affinity errors in LangGraph workers
checkpoint_conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(checkpoint_conn)


class ExtractedMemories(BaseModel):
    memories: List[str] = Field(default_factory=list, description="Durable long-term user facts.")


memory_extractor = model.with_structured_output(ExtractedMemories)


class SQLiteLongTermMemory:
    def __init__(self, db_path="long_term_memory.db"):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )"""
            )

    def get_memories(self, user_id: str) -> list[str]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT content FROM memories WHERE user_id = ? ORDER BY created_at", (user_id,)
            ).fetchall()
        return [r[0] for r in rows]

    def add_memory(self, user_id: str, content: str):
        if content in self.get_memories(user_id):
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO memories (memory_id, user_id, content) VALUES (?, ?, ?)",
                (str(uuid.uuid4()), user_id, content),
            )


long_term_memory = SQLiteLongTermMemory()


def chatbot(state: MessagesState, config):
    user_id = config["configurable"]["user_id"]
    memories = long_term_memory.get_memories(user_id)
    mem_text = "\n".join(f"- {m}" for m in memories) or "No saved long-term memories."
    sys_msg = SystemMessage(content=f"Helpful assistant.\nLong-term memories:\n{mem_text}")
    return {"messages": [model.invoke([sys_msg, *state["messages"]])]}


def save_long_term_memory(state: MessagesState, config):
    user_id = config["configurable"]["user_id"]
    latest_human = next((m.content for m in reversed(state["messages"]) if m.type == "human"), None)
    if latest_human:
        extracted = memory_extractor.invoke(f"Extract durable user facts or return empty list:\n{latest_human}")
        for fact in extracted.memories:
            long_term_memory.add_memory(user_id, fact)
    return {}


builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_node("save_memory", save_long_term_memory)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", "save_memory")
builder.add_edge("save_memory", END)
graph = builder.compile(checkpointer=checkpointer)

# Inspect persisted checkpoints & full state history:
# history = list(graph.get_state_history({"configurable": {"thread_id": "thread_1"}}))
# raw_tuples = list(checkpointer.list({"configurable": {"thread_id": "thread_1"}}))
```

### Pattern 4: Pure LangGraph Vector `Store` Without LangMem (`09_memory_managment_langgraph_raw.ipynb` §8)
```python
import uuid
from dataclasses import dataclass
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

# Vector-indexed store enables semantic search via runtime.store.search(..., query=...)
store = InMemoryStore(index={"dims": 1536, "embed": "openai:text-embedding-3-small"})
checkpointer = InMemorySaver()


@dataclass
class UserContext:
    user_id: str


def search_memories(runtime: Runtime[UserContext], user_id: str, query: str, limit: int = 5):
    namespace = ("users", user_id, "memories")
    results = runtime.store.search(namespace, query=query, limit=limit)
    return [item.value["content"] for item in results]


def save_memories(runtime: Runtime[UserContext], user_id: str, memories: list[str]):
    namespace = ("users", user_id, "memories")
    existing = {item.value["content"] for item in runtime.store.search(namespace)}
    for mem in memories:
        if mem not in existing:
            runtime.store.put(namespace, str(uuid.uuid4()), {"content": mem})
```

### Pattern 5: LangMem Enterprise Hybrid Copilot (Hot-Path Tools + Background `ReflectionExecutor` + Prompt Optimizer) (`08_LangMem_End_to_End.ipynb`)
```python
from typing import Optional
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint
from langgraph.prebuilt import create_react_agent
from langgraph.store.memory import InMemoryStore
from langmem import (
    ReflectionExecutor,
    create_manage_memory_tool,
    create_memory_store_manager,
    create_prompt_optimizer,
    create_search_memory_tool,
)
from pydantic import BaseModel, Field

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
store = InMemoryStore(index={"dims": 1536, "embed": "openai:text-embedding-3-small"})
NAMESPACE = ("final_copilot", "{org_id}", "{user_id}", "long_term")


class ProjectFact(BaseModel):
    topic: str = Field(description="Category, e.g. retrieval, security, deployment")
    fact: str = Field(description="Standalone durable decision or constraint")
    rationale: Optional[str] = None
    status: str = "active"


# 1. Hot-path tools (agent decides when to search or mutate memory mid-turn)
manage_tool = create_manage_memory_tool(
    namespace=NAMESPACE,
    actions_permitted=("create", "update", "delete"),
    instructions="Persist only durable decisions/preferences. Never store secrets or raw PII.",
)
search_tool = create_search_memory_tool(
    namespace=NAMESPACE,
    instructions="Search before answering requests that depend on prior sessions or decisions.",
)

# 2. Procedural optimization from labeled trajectories (offline candidate generation)
optimizer = create_prompt_optimizer(
    llm, kind="gradient", config={"max_reflection_steps": 2, "min_reflection_steps": 1}
)
# optimized_prompt = optimizer.invoke({"trajectories": trajectories, "prompt": base_prompt})

agent = create_react_agent(
    llm,
    tools=[search_tool, manage_tool],
    store=store,
    checkpointer=InMemorySaver(),
    prompt="You are a senior enterprise GenAI architecture copilot.",
)

# 3. Background consolidation manager + ReflectionExecutor (off the critical response path)
bg_manager = create_memory_store_manager(
    llm,
    schemas=[ProjectFact],
    instructions="Consolidate durable decisions. Reconcile contradictions instead of duplicating.",
    namespace=NAMESPACE,
    store=store,
    query_limit=8,
    enable_inserts=True,
    enable_deletes=True,
)
reflection = ReflectionExecutor(bg_manager, store=store)


@entrypoint(store=store)
async def background_chat(message: str):
    response = await llm.ainvoke([{"role": "user", "content": message}])
    # In production, set after_seconds=1800 to debounce rapid turns instead of blocking
    reflection.submit(
        {"messages": [{"role": "user", "content": message}, response]},
        after_seconds=0,
    )
    return response
```

### Pattern 6: Production Persistence Template (`AsyncPostgresStore` + `AsyncPostgresSaver`) (`08_LangMem_End_to_End.ipynb` §J)
```python
import os
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.prebuilt import create_react_agent
from langgraph.store.postgres.aio import AsyncPostgresStore
from langmem import create_manage_memory_tool, create_memory_store_manager, create_search_memory_tool

POSTGRES_URI = os.getenv(
    "POSTGRES_URI",
    "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable",
)


async def build_production_agent(llm):
    async with (
        AsyncPostgresStore.from_conn_string(POSTGRES_URI) as pg_store,
        AsyncPostgresSaver.from_conn_string(POSTGRES_URI) as pg_checkpointer,
    ):
        # Run setup() once during deployment/migrations, NOT on every incoming request
        await pg_store.setup()
        await pg_checkpointer.setup()

        ns = ("enterprise", "{org_id}", "{user_id}", "long_term")
        pg_manager = create_memory_store_manager(
            llm, namespace=ns, store=pg_store, enable_inserts=True, enable_deletes=True
        )
        pg_agent = create_react_agent(
            llm,
            tools=[create_search_memory_tool(namespace=ns), create_manage_memory_tool(namespace=ns)],
            store=pg_store,
            checkpointer=pg_checkpointer,
        )
        return pg_agent, pg_manager
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Scope vs. Durability Confusion (`09` §§3, 5):** `InMemoryStore` provides *cross-thread long-term scope* but is wiped on restart; `SqliteSaver`/`PostgresSaver` provides *restart-safe durability* but remains *thread-scoped short-term memory*. Likewise, summarizing a conversation compresses short-term context—it does **not** create long-term user memory.
- **Observed Bug — `RAGAssistant` Message Duplication & Ordering (`07_memory_management.ipynb` Cell 65):** `chat()` calls `self.memory.add_user_message(user_input)` *before* `rewrite_query()` and `generate_answer()`, and `generate_answer()` then builds `[system_msg, {"role": "user", "content": standalone_query}, *self.memory.memory]`. This puts the standalone query *before* the conversation history and sends the current user question **twice** (and also duplicates it inside `rewrite_query()`). Fix: rewrite and build the prompt *before* appending, or slice `self.memory.memory[:-1]` ahead of the current query.
- **Observed Bug — Dataclass Class-Attribute Mutation (`06_memory_in_langgraph.ipynb` Cell 11):** `Context.user_id = str(uuid.uuid4())` mutates the class attribute on `Context` rather than creating an instance. Always pass fresh instances per invocation: `context=Context(user_id=user_id)`.
- **Observed Discrepancy — Markdown vs. Code Vector Backends & Embedding Dimensions (`07_memory_management.ipynb` Cells 66–69, 80–82):** Cell 66 markdown refers to FAISS, whereas Cells 67–69 use `InMemoryVectorStore` + `GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")`. Cell 80 sets `index={"dims": 768, "embed": "google_genai:gemini-embedding-001"}`, while Cells 81–82 describe `text-embedding-3-small` (`dims: 1536`). Always verify that `index["dims"]` matches your configured embedding model's output dimensionality.
- **Gemini `response.content` Return Type (`07_memory_management.ipynb` Cells 9, 93, 121):** `google_genai:gemini-3.1-flash-lite` can return `response.content` as a list of content blocks (`[{"type": "text", "text": "..."}]`) instead of a plain `str`. Cell 93 indexes `content[0]["text"]` unconditionally (which crashes if a provider returns `str`); safely normalize with `content if isinstance(content, str) else content[0]["text"]`.
- **SQLite Thread Safety, WAL Sidecar Files & Scale Limits (`07` Cell 108, `09` Cell 25):**
  - Always pass `check_same_thread=False` to `sqlite3.connect("checkpoints.db", check_same_thread=False)` when using `SqliteSaver` so LangGraph worker threads do not raise SQLite thread-affinity errors.
  - SQLite WAL mode creates companion `checkpoints.db-wal` and `checkpoints.db-shm` files alongside `checkpoints.db`—keep them together during backups or migrations.
  - Pure-Python cosine similarity over JSON-serialized embeddings in SQLite (`09` Cell 25) is fine for local demos but does not scale; graduate to `AsyncPostgresStore` + `AsyncPostgresSaver` (running `await setup()` during deployment, not per request).
- **Exact-String Dedup vs. Contradiction Reconciliation (`07` Cell 110, `09` Cells 25/31/41):** Custom `if memory not in existing_memories:` misses semantic duplicates and leaves outdated facts active alongside newer ones (e.g., old `900 ms` SLO coexisting with updated `650 ms` SLO). LangMem's `create_memory_manager` / `create_memory_store_manager` reconciles contradictions via **insert → reconcile → update/delete**.
- **Two Store/User Injection Patterns (`Runtime[Context]` vs. `config["configurable"]`):** When using `context_schema=Context`, pass `context=Context(user_id=...)` to `graph.invoke()`. When using `get_store()`/`get_config()` or LangMem templated namespaces (`("enterprise", "{org_id}", "{user_id}", "long_term")`), pass all template variables under `config={"configurable": {"org_id": ..., "user_id": ..., "thread_id": ...}}`.
- **Background `ReflectionExecutor`, Security & Governance (`08` §§9, 16, 26, J):**
  - Never call `future.result()` on the user-facing request path in production; debounce with `after_seconds` and use a remote executor in serverless runtimes (local threads die with the request).
  - Enforce tenant/user isolation structurally via **namespaces**, never via prompt instructions alone.
  - Explicitly prohibit storing secrets, tokens, credentials, or raw PII in extraction instructions, treat optimized prompts as **candidates** requiring held-out evaluation before rollout, and never substitute inferred memory for an authoritative system of record (CRM/ERP/policy DB).

---

## 5. Active Recall Self-Check

1. **You deploy a LangGraph agent with `AsyncPostgresSaver` (retaining `thread_1` for 2 years) and `InMemoryStore` (for user preferences). Which one is "short-term memory" and which is "long-term memory" in LangGraph terminology, and why?**
   <details><summary>Answer</summary>
   `AsyncPostgresSaver` is **short-term (thread-scoped) memory** even though it is durable for 2 years, because its state is bound to `thread_1` and is not shared with `thread_2`. `InMemoryStore` is **long-term (cross-thread) memory** by scope because its `user_id`-namespaced facts are shared across all threads—even though it is non-persistent and resets on process restart. **Scope and durability are independent axes.**
   </details>

2. **Why is putting `"Only use memories for org acme-bank and user sunny"` in the system prompt insufficient for multi-tenant isolation, and how does LangGraph/LangMem enforce it properly?**
   <details><summary>Answer</summary>
   Prompt instructions can be bypassed by prompt injection or LLM mistakes, and unfiltered vector search would still retrieve another tenant's records into context. Instead, enforce isolation structurally at the storage layer using templated hierarchical namespaces such as `("enterprise", "{org_id}", "{user_id}", "project_facts")` resolved from `config["configurable"]` (or `Runtime[Context]`).
   </details>

3. **When configuring `create_memory_store_manager()`, how do you model a single evolving `UserProfile` differently from a growing collection of `ProjectFact` memories, and what is `default_factory(config)` used for?**
   <details><summary>Answer</summary>
   - For a **collection** (`ProjectFact`), set `enable_inserts=True` (and typically `enable_deletes=True`) so many independently searchable records can be inserted, updated, and deleted.
   - For a **single compact profile** (`UserProfile`), set `enable_inserts=False, enable_deletes=False` and provide a `default=` (static) or `default_factory(config)` (dynamic, e.g., seeding initial constraints using `config["configurable"]["org_id"]`) so the manager evolves one current-state profile object in place.
   </details>

4. **Why do enterprise LangMem copilots combine hot-path tools (`create_search_memory_tool` / `create_manage_memory_tool`) with a background `ReflectionExecutor`, and what does `after_seconds` accomplish?**
   <details><summary>Answer</summary>
   Hot-path tools let the agent consciously search or store critical facts mid-turn when the user explicitly asks to remember/recall something, while a background `create_memory_store_manager` + `ReflectionExecutor` catches and consolidates durable facts the agent didn't explicitly save—without adding extraction latency to the user-facing response. Setting `after_seconds` (e.g., 30–60 minutes) **debounces** rapid chat turns by cancelling/rescheduling redundant extractions so memory runs once over the complete conversation.
   </details>

5. **In conversational RAG (`07_memory_management.ipynb`), why does passing `"After completing it, what learning benefit becomes available?"` directly to a vector retriever fail, and how does `RAGAssistant` solve it?**
   <details><summary>Answer</summary>
   The vector retriever embeds the query in isolation and has no idea what `"it"` refers to (the 6-month probation period discussed in the prior turn), so it retrieves irrelevant chunks. `RAGAssistant` first runs `rewrite_query()` using the running conversation summary + recent turns to rewrite the question into a standalone search query (e.g., *"What learning and development benefit is available after completing probation?"*) before invoking `retriever.invoke()`.
   </details>

6. **Your team switches a retrieval p95 latency target from `900 ms` to `650 ms`. Why does a naive custom `SQLiteLongTermMemory` (`if content in existing_memories: return`) fail here, and how does LangMem's `create_memory_store_manager` handle it?**
   <details><summary>Answer</summary>
   Exact-string deduplication sees `"p95 latency < 650 ms"` as a different string from `"p95 latency < 900 ms"`, so it appends the new fact while leaving the stale `900 ms` fact active—causing contradictory memories at retrieval time. `create_memory_store_manager` first searches existing relevant memories in the `BaseStore`, reconciles contradictions via the LLM, and **updates or deletes** the obsolete `900 ms` record instead of blindly appending.
   </details>

---

## 6. Visual / Handwritten Reference Files

- None — no matching `Notes/Day - X` folder or image-only/handwritten PDF exists for `06_Agentic_AI/04_memory` (`0` image-only PDFs skipped).
