# Module 06 — Agentic AI: Subgraphs & Orchestration Patterns

## 1. Overview & Source Map

As LangGraph systems grow beyond single-agent loops, clean architecture requires two complementary skills: **modular composition via Subgraphs** (packaging multi-node pipelines as reusable components with either shared or isolated state schemas) and **choosing the right Orchestration Pattern** for the task. This submodule covers both: `11_subgraph.ipynb` builds shared-state subgraphs, separate-state `Send` workers, multi-subgraph fan-out with explicit `input_schema`/`output_schema`, and wrapper nodes; `12_different_orchestrator.ipynb` implements the **6 canonical LangGraph orchestration patterns**—clearly distinguishing developer-controlled **workflows** (Patterns 1–5) from runtime-autonomous **agents** (Pattern 6).

### Primary Sources Read (241 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [11_subgraph.ipynb](../../06_Agentic_AI/06_subgraphs_and_orchestration/11_subgraph.ipynb) | 118 (27 / 91) | Shared-state `order_subgraph` (`OrderState`, `xray=True`), separate-state parallel `research_subgraph` via `Send` (`ParentState`, `ResearchWorkerInput`, `ResearchState`, `operator.add`), and 3 `Send` API scenarios (same worker, two different subgraphs with `input_schema`/`output_schema`, single `Send` to wrapper node) |
| 2 | [12_different_orchestrator.ipynb](../../06_Agentic_AI/06_subgraphs_and_orchestration/12_different_orchestrator.ipynb) | 123 (48 / 75) | All 6 standalone LangGraph orchestration patterns: Sequential (`ChainState`), Parallelization (`ParallelState` + Fixed Branches vs. `Send`), Conditional Routing (`RouteDecision`/`RouterState`), Orchestrator–Worker (`Section`/`Sections` + `Send`), Evaluator–Optimizer (`Evaluation`/`EvalState` with 3-attempt cap), and Tool-Calling Agent Loop (`MessagesState` + `ToolNode`) |

### Matching `Notes/` Folders Checked
- [`Notes/Day - 53 Subgraphs and orchestration/`](../../Notes/Day%20-%2053%20Subgraphs%20and%20orchestration/) — contains 1 image-only handwritten PDF (`Class-48-20-sep-2026-handwritten-notes.pdf`, **9 pages**, `0` extractable characters; linked in Section 6 without guessing contents).

---

## 2. Conceptual Deep Dive

### Subgraph Composition & The 6 Orchestration Topologies

```text
  [A] SUBGRAPH INTEGRATION STYLES (11_subgraph.ipynb)
  ───────────────────────────────────────────────────
  Style 1 — Direct Shared-State Node (OrderState shared, expandable via xray=True):
    START ──► validate_request ──► [check_inventory ──► calculate_price] ──► final_response ──► END
                                         (compiled order_subgraph)

  Style 2 — Separate-State Worker + Send Fan-Out (ParentState -> ResearchWorkerInput -> ResearchState):
                                        ┌─► research_worker(t1) ─► research_subgraph ─┐
    START ──► prepare_topics ──► Send() ┼─► research_worker(t2) ─► research_subgraph ─┼─► combine_results ──► END
                                        └─► research_worker(t3) ─► research_subgraph ─┘   (reducer: operator.add)

  [B] THE 6 ORCHESTRATION PATTERNS (12_different_orchestrator.ipynb)
  ──────────────────────────────────────────────────────────────────
  1. Sequential:          START ──► generate ──► improve ──► polish ──► END

  2. Parallel Fan-Out:              ┌─► summary ───┐
                          START ────┼─► keywords ──┼─► aggregate ──► END   (distinct keys -> no reducer)
                                    └─► questions ─┘

  3. Routing:                       ┌─► technical ─► END
                          START ──► router ─┼─► billing ──► END   (Literal structured decision)
                                    └─► general ──► END

  4. Orchestrator-Worker: START ──► orchestrator (Sections plan) ──► Send() ⇉ worker(s) ──► synthesizer ──► END
                                                                               (reducer: operator.add)

  5. Evaluator-Optimizer: START ──► generator ──► evaluator ──(accepted)────────► END
                                        ▲             ├──(needs_improvement)────┘
                                        └─────────────┴──(attempts >= 3)──► stop_evaluation ──► END

  6. Tool-Calling Agent:  START ──► ai_assistant ──(no tool_calls)──► END
                                       │     ▲
                                       ▼     │  (ToolMessage via MessagesState)
                                    ToolNode(multiply, add)
```

### 1. Subgraph Integration & `Send` Patterns Comparison (`11_subgraph.ipynb`)
| Pattern | How Subgraph Connects | State Relationship | Best Use Case |
| :--- | :--- | :--- | :--- |
| **Direct Subgraph Node** (`order_processing`) | `parent.add_node("order_processing", order_subgraph)` | Parent & subgraph share `OrderState` | Grouping cohesive sequential steps; supports `get_graph(xray=True)` expansion |
| **Worker-Invoked Subgraph + `Send`** (`research_worker`) | Routing fn returns `[Send("research_worker", {"topic": t}) ...]`; worker calls `research_subgraph.invoke(...)` | Parent (`ParentState`), worker (`ResearchWorkerInput`), and subgraph (`ResearchState`) are decoupled | Running one reusable subgraph dynamically for $N$ runtime tasks |
| **Multi-Subgraph `Send`** (`uppercase_graph`, `word_count_graph`) | Routing fn returns `[Send("uppercase_graph", ...), Send("word_count_graph", ...)]` | Explicit `input_schema=BranchInput` & `output_schema=BranchOutput` prevent concurrent writes to `text` | Parallel fan-out to heterogeneous registered subgraphs |
| **Single `Send` → Wrapper Node** (`two_graph_wrapper`) | Routing fn returns one `Send("two_graph_wrapper", ...)`; wrapper invokes both subgraphs sequentially | Wrapper adapts `WrapperState` and merges outputs | Grouping operations that must run sequentially as one unit |

### 2. Fixed Parallel Branches vs. `Send` API (`12_different_orchestrator.ipynb` §2.5)
| Question | Fixed Parallel Branches (`add_edge`) | Dynamic `Send()` (`add_conditional_edges`) |
| :--- | :--- | :--- |
| **When are tasks decided?** | At graph build time (static topology) | At runtime when the routing function executes |
| **How many tasks run?** | Fixed count (e.g., always 3: `summary`, `keywords`, `questions`) | Dynamic count ($N$ articles, topics, or planned report sections) |
| **Payload per task** | Each branch reads the shared parent state | Each `Send(node_name, payload)` passes a custom state payload |
| **Reducer needed?** | Only if multiple branches write to the **same** state key (distinct keys need no reducer) | Yes when parallel workers append to a shared list (`Annotated[list[str], operator.add]`) |

### 3. The 6 Orchestration Patterns Matrix (`12_different_orchestrator.ipynb`)
| # | Pattern | Type | Approx. Model Calls | Key Schemas / State | Best Use Case |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | **Sequential Workflow** | Workflow | 3 | `ChainState` (`topic`, `draft`, `improved`, `final`) | Fixed multi-stage refinement pipeline |
| 2 | **Parallelization** | Workflow | 3 | `ParallelState` (`summary`, `keywords`, `questions`, `final_output`) | Independent fixed tasks merged at an aggregator |
| 3 | **Conditional Routing** | Workflow | 2 | `RouteDecision(BaseModel)`, `RouterState` | Dispatching a query to exactly one specialist |
| 4 | **Orchestrator–Worker** | Workflow | `1 + N` | `Section`, `Sections`, `OrchestratorState`, `WorkerState` | Breaking a large task into LLM-planned dynamic subtasks |
| 5 | **Evaluator–Optimizer** | Workflow | 2–6 | `Evaluation(BaseModel)`, `EvalState` (`attempts`) | Iterative quality critique & revision with bounded retries |
| 6 | **Tool-Calling Agent Loop** | **Agent** | Variable | `MessagesState`, `@tool`, `ToolNode` | Open-ended tasks where the LLM decides which tools to call |

### Key `Send` API Mechanics (`11_subgraph.ipynb` §§2.5, 3.4)
- **Routing Function vs. Node:** In `add_conditional_edges(source="prepare_topics", path=distribute_topics, path_map=["research_worker"])`, `distribute_topics` is a **routing function** (not a registered node) returning `list[Send]`.
- **Purpose of `path_map`:** Passing `path_map=["research_worker"]` informs graph validation and lets static Mermaid diagrams draw the dynamic route—it does *not* spawn workers itself.
- **Parallel Tasks $\neq$ Guaranteed OS Threads:** LangGraph's runtime schedules parallel `Send` executions concurrently; never assume a fixed completion order or distinct OS threads.

---

## 3. Core Implementation Patterns

### Pattern 1: Shared-State Subgraph Added Directly as a Parent Node (`11_subgraph.ipynb` §1)
```python
from typing import TypedDict
from langgraph.graph import END, START, StateGraph


class OrderState(TypedDict):
    product: str
    quantity: int
    inventory_status: str
    total_price: float
    final_response: str


PRODUCT_CATALOG = {
    "Keyboard": {"stock": 5, "unit_price": 500.0},
    "Mouse": {"stock": 10, "unit_price": 250.0},
}


def check_inventory(state: OrderState):
    is_available = PRODUCT_CATALOG[state["product"]]["stock"] >= state["quantity"]
    return {"inventory_status": "Available" if is_available else "Unavailable"}


def calculate_price(state: OrderState):
    if state["inventory_status"] != "Available":
        return {"total_price": 0.0}
    return {"total_price": state["quantity"] * PRODUCT_CATALOG[state["product"]]["unit_price"]}


# 1. Compile the subgraph independently
sub_builder = StateGraph(OrderState)
sub_builder.add_node("check_inventory", check_inventory)
sub_builder.add_node("calculate_price", calculate_price)
sub_builder.add_edge(START, "check_inventory")
sub_builder.add_edge("check_inventory", "calculate_price")
sub_builder.add_edge("calculate_price", END)
order_subgraph = sub_builder.compile()

# 2. Register compiled subgraph directly as a node in the parent (shared OrderState)
parent_builder = StateGraph(OrderState)
parent_builder.add_node("validate_request", validate_request)
parent_builder.add_node("order_processing", order_subgraph)  # Direct subgraph node
parent_builder.add_node("final_response", create_final_response)
parent_builder.add_edge(START, "validate_request")
parent_builder.add_edge("validate_request", "order_processing")
parent_builder.add_edge("order_processing", "final_response")
parent_builder.add_edge("final_response", END)
order_graph = parent_builder.compile()

# xray=True expands nested direct subgraphs inside the Mermaid diagram
print(order_graph.get_graph(xray=True).draw_mermaid())
```

### Pattern 2: Separate-State Parallel Subgraph + Multi-Subgraph `Send` with `output_schema` (`11_subgraph.ipynb` §§2, 3.2)
```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


# --- A. Worker-invoked separate-state subgraph ---
class ParentState(TypedDict):
    topics: list[str]
    research_results: Annotated[list[str], operator.add]  # Reducer required for parallel fan-in
    final_answer: str


class ResearchWorkerInput(TypedDict):
    topic: str


def distribute_topics(state: ParentState):
    return [Send("research_worker", {"topic": topic}) for topic in state["topics"]]


def research_worker(state: ResearchWorkerInput):
    # Adapter bridges ResearchWorkerInput -> ResearchState -> ParentState.research_results
    sub_res = research_subgraph.invoke({"topic": state["topic"], "research": "", "summary": ""})
    return {"research_results": [f"## {state['topic']}\n\n{sub_res['summary']}"]}


# --- B. Multi-subgraph Send with explicit input_schema / output_schema ---
class BranchInput(TypedDict):
    text: str


class BranchOutput(TypedDict):
    results: list[str]  # Returning ONLY `results` prevents parallel write collisions on `text`


class BranchState(TypedDict):
    text: str
    results: list[str]


class MultiGraphState(TypedDict):
    text: str
    results: Annotated[list[str], operator.add]
    final_answer: str


uppercase_builder = StateGraph(BranchState, input_schema=BranchInput, output_schema=BranchOutput)
uppercase_builder.add_node("make_uppercase", lambda s: {"results": [f"Uppercase: {s['text'].upper()}"]})
uppercase_builder.add_edge(START, "make_uppercase")
uppercase_builder.add_edge("make_uppercase", END)
uppercase_graph = uppercase_builder.compile()


def send_to_different_subgraphs(state: MultiGraphState):
    return [
        Send("uppercase_graph", {"text": state["text"]}),
        Send("word_count_graph", {"text": state["text"]}),
    ]
```

### Pattern 3: Fixed Parallel Fan-Out/Fan-In & Structured Conditional Routing (`12_different_orchestrator.ipynb` §§2–3)
```python
from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


# --- Fixed Parallelization (distinct keys -> no reducer needed) ---
class ParallelState(TypedDict):
    topic: str
    summary: str
    keywords: str
    questions: str
    final_output: str


def build_parallel_graph():
    builder = StateGraph(ParallelState)
    builder.add_node("summary", create_summary)
    builder.add_node("keywords", extract_keywords)
    builder.add_node("questions", create_questions)
    builder.add_node("aggregate", aggregate)

    # FAN OUT from START -> 3 independent branches
    builder.add_edge(START, "summary")
    builder.add_edge(START, "keywords")
    builder.add_edge(START, "questions")
    # FAN IN: aggregate waits until all 3 branches complete
    builder.add_edge("summary", "aggregate")
    builder.add_edge("keywords", "aggregate")
    builder.add_edge("questions", "aggregate")
    builder.add_edge("aggregate", END)
    return builder.compile()


# --- Conditional Routing (structured Literal classification) ---
class RouteDecision(BaseModel):
    route: Literal["technical", "billing", "general"]


class RouterState(TypedDict):
    query: str
    route: str
    response: str


router_model = model.with_structured_output(RouteDecision)


def router(state: RouterState):
    decision = router_model.invoke(f"Classify query (technical/billing/general):\n{state['query']}")
    return {"route": decision.route}


def build_routing_graph():
    builder = StateGraph(RouterState)
    builder.add_node("router", router)
    builder.add_node("technical", technical_support)
    builder.add_node("billing", billing_support)
    builder.add_node("general", general_support)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {"technical": "technical", "billing": "billing", "general": "general"},
    )
    builder.add_edge("technical", END)
    builder.add_edge("billing", END)
    builder.add_edge("general", END)
    return builder.compile()
```

### Pattern 4: Orchestrator–Worker with Structured Planning & `Send()` (`12_different_orchestrator.ipynb` §4)
```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel


class Section(BaseModel):
    name: str
    description: str


class Sections(BaseModel):
    sections: list[Section]


class OrchestratorState(TypedDict):
    topic: str
    sections: list[Section]
    completed_sections: Annotated[list[str], operator.add]
    final_report: str


class WorkerState(TypedDict):
    section: Section
    completed_sections: Annotated[list[str], operator.add]


planner = model.with_structured_output(Sections)


def orchestrator(state: OrchestratorState):
    plan = planner.invoke(f"Create a report plan with sections for:\n{state['topic']}")
    return {"sections": plan.sections}


def assign_workers(state: OrchestratorState):
    # Dynamically spawn 1 worker execution per planned section
    return [Send("worker", {"section": s}) for s in state["sections"]]


def worker(state: WorkerState):
    sec = state["section"]
    resp = model.invoke(f"Write section '{sec.name}': {sec.description}")
    return {"completed_sections": [f"## {sec.name}\n\n{resp.content}"]}


def synthesizer(state: OrchestratorState):
    return {"final_report": "\n\n".join(state["completed_sections"])}


builder = StateGraph(OrchestratorState)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("synthesizer", synthesizer)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", assign_workers, ["worker"])  # path_map shows dynamic route
builder.add_edge("worker", "synthesizer")
builder.add_edge("synthesizer", END)
orchestrator_worker_graph = builder.compile()
```

### Pattern 5: Bounded Evaluator–Optimizer Loop & Tool-Calling Agent Loop (`12_different_orchestrator.ipynb` §§5–6)
```python
from typing import Literal, TypedDict
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel


# --- Pattern 5: Evaluator-Optimizer (bounded to max 3 attempts) ---
class Evaluation(BaseModel):
    status: Literal["accepted", "needs_improvement"]
    feedback: str


class EvalState(TypedDict):
    topic: str
    answer: str
    feedback: str
    status: str
    attempts: int


def evaluation_route(state: EvalState) -> Literal["accepted", "needs_improvement", "max_attempts"]:
    if state["status"] == "accepted":
        return "accepted"
    if state["attempts"] >= 3:          # Mandatory loop guard prevents infinite retries
        return "max_attempts"
    return "needs_improvement"


def stop_evaluation(state: EvalState):
    return {
        "status": "max_attempts_reached",
        "feedback": f"Stopped after {state['attempts']} attempts. Last feedback: {state['feedback']}",
    }


# --- Pattern 6: Tool-Calling Agent Loop ---
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


tools = [multiply, add]
model_with_tools = model.bind_tools(tools)
tool_node = ToolNode(tools)


def ai_assistant(state: MessagesState):
    return {"messages": [model_with_tools.invoke(state["messages"])]}


def should_continue(state: MessagesState):
    return "tools" if state["messages"][-1].tool_calls else "end"


agent_builder = StateGraph(MessagesState)
agent_builder.add_node("ai_assistant", ai_assistant)
agent_builder.add_node("tools", tool_node)
agent_builder.add_edge(START, "ai_assistant")
agent_builder.add_conditional_edges("ai_assistant", should_continue, {"tools": "tools", "end": END})
agent_builder.add_edge("tools", "ai_assistant")  # Loop tool output back to LLM
agent_graph = agent_builder.compile()
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Parallel Writes to Shared Keys Without Reducers (or `output_schema`) Fail:** If multiple `Send` workers write to `research_results` or `completed_sections` without `Annotated[list[str], operator.add]`, LangGraph raises a concurrent state update error. Likewise, in `11_subgraph.ipynb` §3.2, `uppercase_graph` and `word_count_graph` explicitly declare `output_schema=BranchOutput` (returning *only* `results`) so neither branch writes `text` back to `MultiGraphState` concurrently.
- **One `Send` Object = One Registered Destination String:** Passing a list of node names into a single `Send(...)` is invalid. Return a `list[Send]` for LangGraph-managed parallel fan-out, or send a single `Send` to a **wrapper node** (`two_graph_wrapper`) when multiple subgraphs should execute sequentially as one task.
- **`path_map` on `add_conditional_edges` for `Send` Visualization:** Always pass `path_map=["research_worker"]` (or `["worker"]`) to `add_conditional_edges(...)` when using `Send`—otherwise static Mermaid diagrams display disconnected nodes. Remember that `path_map` only declares valid destinations; `Send` creates the runtime tasks.
- **`xray=True` Only Expands Direct Subgraphs:** `order_graph.get_graph(xray=True)` expands `order_subgraph` because it was registered directly via `add_node("order_processing", order_subgraph)`. When a subgraph is invoked procedurally inside a worker node (`research_subgraph.invoke(...)`), `xray=True` on the parent graph will not expand it.
- **Unbounded Loops & Unordered Parallel Fan-In:** Never build an Evaluator–Optimizer cycle without a hard retry cap (`attempts >= 3` → `stop_evaluation`). Also never rely on parallel `Send` workers completing in input order—include section titles or sequence indices if deterministic synthesis order matters.
- **Observed Notebook Discrepancies (`11_subgraph.ipynb` & `12_different_orchestrator.ipynb`):**
  - **`12_different_orchestrator.ipynb` (Cells 1, 7, 10 vs. Cell 11):** Architecture overview, setup markdown, and top comments mention `ChatOpenAI` (`gpt-4.1-mini`) and `OPENAI_API_KEY`, while the actual code imports and initializes `ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)` (which requires `GOOGLE_API_KEY`).
  - **`12_different_orchestrator.ipynb` (Cell 89):** Contains a stray duplicated `### 1.4 Test the Sequential Workflow` markdown cell directly inside Section 5 (Evaluator–Optimizer).
  - **`12_different_orchestrator.ipynb` (Cells 6, 109 vs. Cells 112, 114):** The Code Map and Section 6 prose name the agent node `agent_node`, while the code defines and registers `ai_assistant`.
  - **`11_subgraph.ipynb` (Cell 37):** The final redefinition of `run_order_workflow()` omits `return result`, causing `order_result` to be `None`.

---

## 5. Active Recall Self-Check

1. **When should you add a compiled subgraph directly via `parent.add_node("sub", subgraph)` vs. invoking `subgraph.invoke(...)` inside a worker node?**
   <details><summary>Answer</summary>
   Add a compiled subgraph directly when the parent and subgraph **share the same state schema** (like `OrderState`) and you want automatic state handoff plus `get_graph(xray=True)` expansion. Invoke `subgraph.invoke(...)` inside a worker/adapter node when parent, worker, and subgraph have **different state schemas** (like `ParentState` → `ResearchWorkerInput` → `ResearchState`) or when fanning out dynamically with `Send`.
   </details>

2. **In `11_subgraph.ipynb` §3.2 (`uppercase_graph` and `word_count_graph`), why did both subgraphs define `output_schema=BranchOutput` containing only `results: list[str]` instead of returning `BranchState`?**
   <details><summary>Answer</summary>
   Because both subgraphs run in parallel and receive `text` from `MultiGraphState`. If both returned full `BranchState` (including `text`), LangGraph would see two concurrent writes to the non-reduced `text` key in the same superstep and raise an invalid concurrent update error. Restricting `output_schema` to `results` ensures only the reduced `Annotated[list[str], operator.add]` key is updated.
   </details>

3. **Why does Pattern 2 (`ParallelState`: `summary`, `keywords`, `questions`) in `12_different_orchestrator.ipynb` run 3 nodes in parallel *without* any `operator.add` reducer, whereas Pattern 4 (`OrchestratorState`: `completed_sections`) fails without one?**
   <details><summary>Answer</summary>
   A reducer is required only when multiple parallel branches write to the **same** state key. In Pattern 2, `create_summary`, `extract_keywords`, and `create_questions` write to three **distinct** keys (`summary`, `keywords`, `questions`). In Pattern 4, $N$ parallel `worker` tasks all write to `completed_sections`, so `Annotated[list[str], operator.add]` is required to merge their lists safely.
   </details>

4. **You need to (a) run 3 fixed checks (`keywords`, `questions`, `summary`) on every uploaded document, and (b) summarize a variable list of `N` uploaded articles. Which should use fixed parallel edges vs. `Send()`, and why?**
   <details><summary>Answer</summary>
   Use **fixed parallel edges** (`add_edge(START, ...)`) for (a) because the 3 jobs are known at graph build time and always run on the same parent state. Use **`Send()`** inside a conditional routing function for (b) because the task count `N` and per-article payloads are only known at runtime.
   </details>

5. **What happens if a routing function returns `Send(["uppercase_graph", "word_count_graph"], {"text": ...})`? How do you run both subgraphs in parallel vs. sequentially?**
   <details><summary>Answer</summary>
   It fails—a single `Send` object always accepts **one** registered destination node name. To run both subgraphs in **parallel**, return a list of two `Send` objects: `[Send("uppercase_graph", ...), Send("word_count_graph", ...)]`. To run them **sequentially** as one unit of work, return one `Send("two_graph_wrapper", ...)` targeting a wrapper node that calls `uppercase_graph.invoke(...)` followed by `word_count_graph.invoke(...)`.
   </details>

6. **How does the Evaluator–Optimizer graph prevent infinite loops, and what fundamentally separates Patterns 1–5 (Workflows) from Pattern 6 (Tool-Calling Agent Loop)?**
   <details><summary>Answer</summary>
   In Evaluator–Optimizer, `generator` increments `attempts`, and `evaluation_route` checks `if state["attempts"] >= 3: return "max_attempts"`, routing to `stop_evaluation` (`status="max_attempts_reached"`) before `END`. Patterns 1–5 are **workflows** because the developer's graph topology controls the steps (even Orchestrator–Worker runs fixed worker templates), whereas Pattern 6 is an **agent** because the LLM dynamically decides at runtime whether to call tools (`multiply`, `add`) and for how many turns before stopping.
   </details>

---

## 6. Visual / Handwritten Reference Files

- [`Class-48-20-sep-2026-handwritten-notes.pdf`](../../Notes/Day%20-%2053%20Subgraphs%20and%20orchestration/Class-48-20-sep-2026-handwritten-notes.pdf) — **9 pages** (image-only handwritten whiteboard notes; `0` extractable text characters — review visually alongside Section 2 diagrams).
