# Module 06 — Agentic AI: LangGraph Basics & Agentic RAG Routing

## 1. Overview & Source Map

**LangGraph** is LangChain's low-level **finite state machine (FSM)** framework for building stateful, cyclic, multi-actor agentic applications. Unlike linear LCEL chains, LangGraph gives explicit control over **typed shared state, message reducers, conditional routing, quality validation, and self-correcting retry loops**. This foundational notebook progresses across four architectures: simple `TypedDict` graphs → a `MessagesState` chatbot (`ChatGroq`) → a decoupled token-tracking pipeline (`NotRequired`) → an **Enterprise Agentic RAG** system with Supervisor routing (`RAG` / `LLM` / `WEB`), a 5-criterion Validator, and a bounded retry loop.

### Primary Sources Read (131 Cells Total)
| # | Source | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [01_Langraph_introduction.ipynb](../../06_Agentic_AI/01_langgraph_basics/01_Langraph_introduction.ipynb) | 131 (30 / 101) | `TypedDict` state & sequential nodes, `MessagesState` + `add_messages` + `ChatGroq`, `NotRequired` token-metadata pipeline, Enterprise Agentic RAG (Supervisor + `RAG`/`LLM`/`WEB` + Validator + retry loop) |

### Matching `Notes/` Folder Checked
- `Notes/Day - 40 Agentic AI and Multiagentic AI Introduction/` → `Class-40-Handwritten-Notes-Agentic-AI.pdf` *(10 pages, image-only/handwritten — listed in Section 6)*

---

## 2. Conceptual Deep Dive

### Core LangGraph Execution Loop & Enterprise Agentic RAG Architecture

```text
  [A] CORE LANGGRAPH FSM LIFECYCLE
  ────────────────────────────────
  START ──► Node(state) ──► returns partial dict {k: v}
                                  │
                                  ▼  Merge into State (overwrite OR reducer e.g. add_messages)
                     Edge / Conditional Router(state) ──► Next Node or END

  [B] ENTERPRISE AGENTIC RAG WITH SUPERVISOR & VALIDATION LOOP (Section 4)
  ────────────────────────────────────────────────────────────────────────
                           START (initial_state)
                                    │
                                    ▼
                        ┌──────────────────────┐
              ┌────────►│   Supervisor Node    │  (Structured RouteDecision; reads
              │         │ (increments attempts,│   used_routes & validation_feedback;
              │         │  clears draft/ctx)   │   picks RAG / LLM / WEB)
              │         └──────────┬───────────┘
              │                    │  add_conditional_edges("Supervisor", router)
              │        ┌───────────┼───────────┐
              │        ▼           ▼           ▼
              │   [RAG Node]  [LLM Node]  [WEB Node]
              │   (Chroma k=3) (General)   (Tavily)
              │        └───────────┼───────────┘
              │                    ▼
              │         ┌──────────────────────┐
              │         │    Validator Node    │  (Structured ValidationResult:
              │         │ 5 criteria, 0–10 sc. │   passed, score >= 7, feedback)
              │         └──────────┬───────────┘
              │                    │  add_conditional_edges("Validator", validation_router)
              │        ┌───────────┼───────────┐
              │  FAIL  │           │ PASS      │ FAIL & attempts >= MAX_ATTEMPTS (3)
              │ (< 3)  │           ▼           ▼
              └────────┘     [Final Node]  [Failed Node]
                                   │           │
                                   └─────┬─────┘
                                         ▼
                                        END
```

---

### Four-Stage Progression in `01_Langraph_introduction.ipynb`

#### 1. Core Fundamentals: State, Nodes, Edges & Compilation (Cells 2–35)
- **State (`TypedDict`):** Central dictionary schema passed to every node (e.g., `class State(TypedDict): message: str`).
- **Nodes:** Standard Python functions taking `state` and returning a **partial dict** of updates (`return {"text": state["text"] + " from first function"}`). Without a reducer, returning a key **overwrites** its previous value.
- **Edges & Compilation:** `builder = StateGraph(State)` → `add_node(...)` → `add_edge(START, "func1")` → `add_edge("func1", "func2")` → `add_edge("func2", END)` → `app = builder.compile()`.
- **Visualization & Execution:** `display(Image(app.get_graph().draw_mermaid_png()))` renders the Mermaid graph; `app.invoke({"text": "..."})` runs it and returns the final merged state.

#### 2. Conversational Chatbot with `MessagesState` & `ChatGroq` (Cells 36–54)
- Initializes `ChatGroq(model="openai/gpt-oss-20b", temperature=0.6, reasoning_format="hidden")` after validating `GROQ_API_KEY` from `.env`.
- **`MessagesState` & `add_messages` Reducer:** Instead of overwriting `state["messages"]`, `MessagesState` uses LangGraph's built-in `add_messages` reducer so returning `{"messages": [response]}` **appends** the new `AIMessage` to the existing list of `BaseMessage` objects.

#### 3. Decoupled Metadata Tracking Pipeline with `NotRequired` (Cells 55–72)
- Uses `typing_extensions.NotRequired` so callers only supply `{"question": "..."}` while downstream nodes populate `answer`, `response` (raw `AIMessage`), `input_tokens`, `output_tokens`, and `total_tokens`.
- **Clean separation of concerns:** `llm_node` generates the answer and saves the raw `AIMessage`; `token_counter` reads `state["response"].usage_metadata` to extract token counts without mixing telemetry into prompt logic.

#### 4. Enterprise Agentic RAG with Supervisor Routing & Validation Loop (Cells 73–131)
- **Backing Tools:**
  - *Internal RAG:* `DirectoryLoader` (`TextLoader`, `*.txt`) → `RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)` → `HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")` → `Chroma(collection_name="usa_economy")` retriever (`k=3`).
  - *Real-Time Web:* `TavilySearch(max_results=5, search_depth="advanced", topic="general")`.
- **Structured Outputs (`method="json_schema"`):**
  - `RouteDecision`: `route: Literal["RAG", "LLM", "WEB"]`, `reasoning: str`.
  - `ValidationResult`: `passed: bool`, `score: int` (`ge=0, le=10`), `feedback: str`.
- **`AgentState(TypedDict, total=False)`:** Makes all keys optional at init while tracking `question`, `route`, `route_reasoning`, `context`, `draft_answer`, `validation_passed`, `validation_score`, `validation_feedback`, `attempts`, `used_routes`, and `final_answer`.
- **Self-Correction Mechanics:**
  - `supervisor_node` inspects `used_routes` and `validation_feedback` to pick a better route on retry, appends immutably (`used_routes + [route]`), increments `attempts`, and clears stale `context` and `draft_answer`.
  - `validator_node` scores the draft across **5 criteria** (*Relevance, Correctness, Completeness, Hallucination, Source Grounding per route*) and passes only if `score >= 7` with no major factual/grounding issues.
  - `validation_router` routes to `"Final"` if `validation_passed`, else `"Failed"` if `attempts >= MAX_ATTEMPTS` (`3`), else loops back to `"Supervisor"`. Executed with `{"recursion_limit": 30}` as a runtime loop guard.

---

### Comparison & Trade-Off Tables

#### 1. LangGraph State Schema Options (Cell 54 & §3–4)
| State Schema | Key Behavior | Best For |
| :--- | :--- | :--- |
| **`TypedDict`** | Lightweight dict; keys overwrite by default unless annotated with a reducer | Most general-purpose graphs |
| **`TypedDict` + `NotRequired` / `total=False`** | Allows partial input dicts while downstream nodes populate output/telemetry fields | Multi-stage pipelines (`llm_node → token_counter`, `AgentState`) |
| **`MessagesState`** | Pre-configured `messages` list with **`add_messages`** reducer (auto-appends) | Conversational chatbots & tool-calling agents |
| **`Dataclass`** | Object-oriented attribute access with default values | Pythonic class-based state |
| **`Pydantic BaseModel`** | Strict runtime type validation, constraints (`ge`, `le`), and defaults | Strict input/output validation & structured LLM outputs |

#### 2. Supervisor Execution Nodes & Grounding Rules (§4)
| Route | Trigger Conditions | Backing Source | Validator Grounding Rule |
| :--- | :--- | :--- | :--- |
| **`RAG`** | Internal US economy docs (GDP, debt, sectors, industrial growth) | Chroma (`usa_economy`, `k=3`) | Must be supported strictly by retrieved chunks |
| **`WEB`** | Current/today/latest/realtime news, stock prices, weather, outdated RAG | `TavilySearch` (`max_results=5`, `advanced`) | Must be supported by web search results (citing URLs/names) |
| **`LLM`** | Greetings, casual chat, stable conceptual / general knowledge | `ChatGroq` (`openai/gpt-oss-20b`) | Suitable for stable knowledge; must not fabricate real-time facts |

---

## 3. Core Implementation Patterns

### Pattern A: `MessagesState` Chatbot with `ChatGroq` (Cells 38–53)
```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END

load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.6,
    reasoning_format="hidden",  # Keeps final response clean without exposing chain-of-thought
)

def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    # MessagesState uses add_messages reducer -> appends AIMessage instead of overwriting
    return {"messages": [response]}

workflow = StateGraph(MessagesState)
workflow.add_node("mybot", call_model)
workflow.add_edge(START, "mybot")
workflow.add_edge("mybot", END)
app = workflow.compile()

result = app.invoke({"messages": [HumanMessage(content="Hi hello, how are you?")]})
```

### Pattern B: Decoupled Token Metadata Pipeline with `NotRequired` (Cells 60–71)
```python
from typing_extensions import TypedDict, NotRequired
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    answer: NotRequired[str]
    response: NotRequired[AIMessage]  # Passed to next node for decoupled usage inspection
    input_tokens: NotRequired[int]
    output_tokens: NotRequired[int]
    total_tokens: NotRequired[int]

def llm_node(state: State):
    response = llm.invoke(state["question"])
    return {"answer": response.content, "response": response}

def token_counter(state: State):
    usage = state["response"].usage_metadata or {}
    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }

wf = StateGraph(State)
wf.add_node("llm", llm_node)
wf.add_node("token_counter", token_counter)
wf.add_edge(START, "llm")
wf.add_edge("llm", "token_counter")
wf.add_edge("token_counter", END)
app = wf.compile()
```

### Pattern C: Structured Output Schemas & `AgentState` (Cells 96–102)
```python
from typing import TypedDict, Literal
from pydantic import BaseModel, Field

class RouteDecision(BaseModel):
    route: Literal["RAG", "LLM", "WEB"] = Field(description="Node that should handle the user query")
    reasoning: str = Field(description="Reason for selecting this node")

class ValidationResult(BaseModel):
    passed: bool = Field(description="True if the generated answer passes validation")
    score: int = Field(ge=0, le=10, description="Quality score from 0 to 10")
    feedback: str = Field(description="Reason for validation result")

# Note: passing .model_json_schema() with method="json_schema" returns a Python dict (decision["route"])
supervisor_model = llm.with_structured_output(schema=RouteDecision.model_json_schema(), method="json_schema")
validator_model = llm.with_structured_output(schema=ValidationResult.model_json_schema(), method="json_schema")

class AgentState(TypedDict, total=False):
    question: str
    route: str
    route_reasoning: str
    context: str
    draft_answer: str
    validation_passed: bool
    validation_score: int
    validation_feedback: str
    attempts: int
    used_routes: list[str]
    final_answer: str
```

### Pattern D: Conditional Routing, Retry Loop & Graph Compilation (Cells 104–125)
```python
MAX_ATTEMPTS = 3

def supervisor_node(state: AgentState):
    used_routes = state.get("used_routes", [])
    decision = supervisor_model.invoke(build_supervisor_prompt(state))
    route = decision["route"]
    return {
        "route": route,
        "route_reasoning": decision["reasoning"],
        "attempts": state.get("attempts", 0) + 1,
        "used_routes": used_routes + [route],  # Immutable copy; never mutate list in place
        "context": "",                         # Clear stale state before next execution attempt
        "draft_answer": "",
    }

def router(state: AgentState):
    return state["route"]

def validation_router(state: AgentState):
    # Check validation_passed BEFORE attempts >= MAX_ATTEMPTS so a pass on attempt 3 succeeds!
    if state["validation_passed"]:
        return "Final"
    if state.get("attempts", 0) >= MAX_ATTEMPTS:
        return "Failed"
    return "Supervisor"

workflow = StateGraph(AgentState)
for name, fn in [("Supervisor", supervisor_node), ("RAG", rag_node), ("LLM", llm_node),
                 ("WEB", web_node), ("Validator", validator_node), ("Final", final_node), ("Failed", failed_node)]:
    workflow.add_node(name, fn)

workflow.add_edge(START, "Supervisor")
workflow.add_conditional_edges("Supervisor", router, {"RAG": "RAG", "LLM": "LLM", "WEB": "WEB"})
for exec_node in ("RAG", "LLM", "WEB"):
    workflow.add_edge(exec_node, "Validator")
workflow.add_conditional_edges("Validator", validation_router, {"Final": "Final", "Supervisor": "Supervisor", "Failed": "Failed"})
workflow.add_edge("Final", END)
workflow.add_edge("Failed", END)

app = workflow.compile()
# recursion_limit acts as a hard runtime safeguard against infinite cyclic loops
result = app.invoke({"question": "What are the major economic challenges of the USA?", "attempts": 0, "used_routes": []}, {"recursion_limit": 30})
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Missing `supervisor_model` binding in Cell 98 (`NameError`):** Cell 97 describes `llm.with_structured_output(schema=RouteDecision.model_json_schema(), method="json_schema")` inside a *Markdown* cell rather than a code cell, so Cell 98 (`supervisor_model.invoke(...)`) raises `NameError` unless explicitly defined first (unlike `validator_model`, which is bound in Cell 100).
- **`method="json_schema"` returns a `dict`, not a Pydantic model:** Passing `schema=Model.model_json_schema(), method="json_schema"` returns plain dicts (`decision["route"]`, `result["passed"]`). Passing the class directly (`llm.with_structured_output(RouteDecision)`) returns a Pydantic object (`decision.route`) instead.
- **State overwrite vs. reducer & single-run scope:** Plain `TypedDict` keys overwrite on each node return; only reducer-annotated fields like `MessagesState.messages` (`add_messages`) append. Also remember: `MessagesState` accumulates messages *within one `.invoke()` run*—persisting memory across separate user turns requires a **Checkpointer** (covered in `04_memory.md`).
- **Shadowing Python's `input` built-in (Cell 52):** `input = {"messages": [...]}` overwrites Python's built-in `input()` function for the rest of the notebook session.
- **Ephemeral Chroma store despite comment (Cell 88):** Cell 88's comment says *"persistent Chroma vector store"*, but omits `persist_directory=...`, leaving `usa_economy` strictly in memory.
- **Tiny demo chunks (`chunk_size=100, chunk_overlap=20`, Cell 85):** Sufficient for a tiny sample file, but in production overly small chunks fragment facts and trigger repeated Validator failures on Completeness.
- **Missing `load_dotenv()` & `TAVILY_API_KEY` check in Section 4 (Cells 77, 92):** Section 4 imports `load_dotenv` without calling it or validating `TAVILY_API_KEY` before instantiating `TavilySearch`.
- **Cyclic-graph safety discipline:** Always clear transient keys (`context`, `draft_answer`) on retry, avoid in-place list `.append()` (`used_routes + [route]`), check `validation_passed` *before* `attempts >= MAX_ATTEMPTS` in `validation_router`, and pass `{"recursion_limit": 30}` on `app.invoke(...)`.

---

## 5. Active Recall Self-Check

1. **Why does returning `{"messages": [response]}` in `call_model(state: MessagesState)` append to conversation history, whereas returning `{"text": ...}` in `function1(state: Areeb)` replaces the previous value?**
   <details><summary>Answer</summary>
   Plain `TypedDict` fields use default overwrite semantics in LangGraph. `MessagesState` annotates `messages` with the built-in `add_messages` reducer, which merges/appends returned message lists onto the existing history instead of replacing it.
   </details>

2. **How does the Section 3 token-tracking graph keep `llm_node` clean while still recording `input_tokens`, `output_tokens`, and `total_tokens`—and why are those fields typed with `NotRequired`?**
   <details><summary>Answer</summary>
   `llm_node` stores the raw `AIMessage` in `state["response"]`, and a separate `token_counter` node reads `state["response"].usage_metadata` to populate token fields. Typing them with `NotRequired[...]` lets callers invoke the graph with just `{"question": "..."}` while keeping static type checking accurate.
   </details>

3. **Running `01_Langraph_introduction.ipynb` top-to-bottom raises `NameError: name 'supervisor_model' is not defined` at Cell 98, and later code accesses `decision["route"]` instead of `decision.route`. Explain both.**
   <details><summary>Answer</summary>
   Cell 97 documents `supervisor_model = llm.with_structured_output(...)` in Markdown rather than a code cell, so `supervisor_model` is never bound in Python. Access uses `decision["route"]` because passing `schema=RouteDecision.model_json_schema(), method="json_schema"` returns a plain Python `dict` rather than a Pydantic model instance.
   </details>

4. **In `validation_router` (`MAX_ATTEMPTS = 3`), what happens if a query passes validation on attempt #3 (`attempts == 3`, `validation_passed == True`), and why is `{"recursion_limit": 30}` also passed to `app.invoke(...)`?**
   <details><summary>Answer</summary>
   Because `validation_router` checks `if state["validation_passed"]: return "Final"` **before** `if state.get("attempts", 0) >= MAX_ATTEMPTS: return "Failed"`, a valid answer on attempt #3 routes cleanly to `"Final"`. `{"recursion_limit": 30}` is LangGraph's hard runtime safety ceiling preventing infinite cycles if routing logic ever malfunctions.
   </details>

5. **Why does `supervisor_node` return `"used_routes": used_routes + [route]`, `"context": ""`, and `"draft_answer": ""` on every pass?**
   <details><summary>Answer</summary>
   Creating a new list (`used_routes + [route]`) avoids mutating LangGraph state in place. Clearing `context` and `draft_answer` guarantees stale evidence or draft text from a failed route (e.g., an outdated RAG hit) never leaks into the next route's validation.
   </details>

6. **Trace what happens when a user asks `"What is the current GDP of China?"` if the Supervisor mistakenly picks `RAG` on Attempt 1.**
   <details><summary>Answer</summary>
   `rag_node` searches the US-economy-only Chroma store and drafts an insufficient-context answer → `validator_node` scores it `< 7` (`validation_passed=False`) with feedback explaining internal docs lack current China GDP → `validation_router` (`attempts=1 < 3`) loops back to `supervisor_node` → Supervisor sees `used_routes=["RAG"]` and feedback, selects `WEB` → `web_node` queries Tavily → `validator_node` passes (`score >= 7`) → `final_node` → `END`.
   </details>

---

## 6. Visual / Handwritten Reference Files

The PDF in `Notes/Day - 40 Agentic AI and Multiagentic AI Introduction/` was inspected with PyMuPDF (`fitz`) and confirmed to be a **100% image-only handwritten scan (0 extractable text characters)**, so its contents were not guessed. Review it visually alongside these notes:

- [Class-40-Handwritten-Notes-Agentic-AI.pdf](../../Notes/Day%20-%2040%20Agentic%20AI%20and%20Multiagentic%20AI%20Introduction/Class-40-Handwritten-Notes-Agentic-AI.pdf) — `Notes/Day - 40 Agentic AI and Multiagentic AI Introduction/Class-40-Handwritten-Notes-Agentic-AI.pdf` *(10 pages, 10 images, 0 text chars)*
