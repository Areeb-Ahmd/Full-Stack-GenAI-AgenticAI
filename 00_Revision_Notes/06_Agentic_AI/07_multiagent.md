# Module 06 — Agentic AI: Multi-Agent Architectures & `Command()`

## 1. Overview & Source Map

When a single agent prompt becomes overloaded with too many responsibilities, tools, or domain rules, **Multi-Agent Architectures** decompose the work across specialized components. Throughout this submodule, the instructor emphasizes one foundational mental model:

> **"Role ≠ Agent. Autonomy and action-selection make it agentic."**
> - **Workflow** = overall execution structure defined by the developer.
> - **Agent** = decision-making component that observes state and dynamically chooses tools/actions.
> - **`Command()`** = a LangGraph **control primitive** (not an agent) that lets a node atomically **update state**, **route (`goto`)** to the next node, or **resume** an interrupted workflow.

### Primary Sources Read (181 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [13_multiagentic-flow.ipynb](../../06_Agentic_AI/07_multiagent/13_multiagentic-flow.ipynb) | 171 (55 / 116) | 8 independent multi-agent architectures: Router, Subagents / Agent-as-Tool (`create_agent`), bounded Supervisor, Handoff (`Command`), decentralized Swarm (`langgraph-swarm==0.1.0`), Hierarchical Supervisor (team subgraphs + 4-level enterprise roadmap), Parallel Collaboration (`Send`), and Coordinator-Guided Peer Network |
| 2 | [14_command().ipynb](../../06_Agentic_AI/07_multiagent/14_command%28%29.ipynb) | 10 (7 / 3) | Deep dive on `Command()` as a control primitive (`goto` + `update` + `resume`), Conditional Edge vs. `Command()`, Triage Handoff flow, and `Command` vs. `Send` |

### Matching `Notes/` Folders Checked
- [`Notes/Day - 54 Multiagentic flow/`](../../Notes/Day%20-%2054%20Multiagentic%20flow/) — contains 1 image-only handwritten PDF (`Class-50-27-sep-2026-handwrittennotes-updated-from-49-class.pdf`, **8 pages**, `0` extractable characters; linked in Section 6).
- [`Notes/Day - 40 Agentic AI and Multiagentic AI Introduction/`](../../Notes/Day%20-%2040%20Agentic%20AI%20and%20Multiagentic%20AI%20Introduction/) — contains 1 image-only handwritten PDF (`Class-40-Handwritten-Notes-Agentic-AI.pdf`, **10 pages**, `0` extractable characters; linked in Section 6).

---

## 2. Conceptual Deep Dive

### Multi-Agent Topologies & `Command()` Control Flow

```text
  [A] THE 8 MULTI-AGENT PATTERNS (13_multiagentic-flow.ipynb)
  ───────────────────────────────────────────────────────────
  1. Router:                 START ─► router ─► {technical | billing | general} ─► END
  2. Subagent-as-Tool:       main_coordinator ◄──(@tool)──► {research | math | writing}_subagent
  3. Supervisor:             START ─► supervisor ◄──► {research | math | writer}_agent ─► finish ─► END
                                         (guard: supervisor_turns >= 6, recursion_limit=20)
  4. Handoff (Command):      START ─► triage ──Command(goto, update)──► {billing | technical}_agent ─► END
  5. Swarm (Decentralized):  math_agent ◄──(create_handoff_tool)──► writer_agent  [InMemorySaver + thread_id]
  6. Hierarchical:           START ─► top_supervisor ─► {research_team | business_team} subgraph ─► END
  7. Parallel Send():        START ─► coordinator ─► Send() ⇉ specialist_worker ─► operator.add ─► aggregator ─► END
  8. Guided Peer Network:    START ─► peer_coordinator ◄──(shared notes)──► {research | analysis | writer}_peer ─► finish ─► END

  [B] Command() 3-IN-1 CONTROL PRIMITIVE (14_command().ipynb)
  ───────────────────────────────────────────────────────────
                                Command()
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
                  goto           update          resume
                    │               │               │
              Where next?     What state      Resume paused
             (dynamic edge)   keys change?    HITL interrupt
```

### 1. All 8 Multi-Agent Patterns Comparison Matrix (`13_multiagentic-flow.ipynb`)
| # | Pattern | Control Style | What Is Actually Agentic? | Typical Model Calls | Key Primitive / Safety Guard |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | **Router** | Single specialist selected | Router classifies; specialists are fixed LLM nodes (routing workflow) | 2 | `RouterDecision(Literal[...])` + `add_conditional_edges` |
| 2 | **Subagents / Agent-as-Tool** | Coordinator delegates via `@tool` | `main_delegation_agent` is agentic; subagents (`tools=[]`) act as LLM workers | Variable | `langchain.agents.create_agent` + `@tool` wrappers |
| 3 | **Supervisor** | Central loop selects workers repeatedly | `supervisor` is agentic controller; workers are specialized LLM nodes | Variable, bounded | `SupervisorDecision`, `operator.add`, `supervisor_turns >= 6`, `recursion_limit=20` |
| 4 | **Handoff** | Triage transfers control to 1 specialist | `triage` decides target; transfers via `Command(goto=..., update=...)` | 2 | `Command[Literal["billing_agent", "technical_agent"]]` |
| 5 | **Swarm** | Decentralized peer-to-peer handoff | **Both** `math_agent` and `writer_agent` have handoff tools & choose transfers | Variable | `langgraph_swarm` (`create_handoff_tool`, `create_swarm`), `InMemorySaver` + `thread_id` |
| 6 | **Hierarchical Supervisor** | Top supervisor selects team subgraph | Scales to 4-level org charts (CEO → Directors → Team Supervisors → Tool Agents) | 3 | `TopSupervisorDecision` + `research_team_graph` / `business_team_graph` |
| 7 | **Parallel Collaboration** | Planner decomposes → parallel workers | Hybrid: LLM planner + `Send()` fan-out + `Aggregator` | `N + 2` | `AgentPlan`, `Send("specialist_worker", ...)`, `operator.add` |
| 8 | **Coordinator-Guided Peer Network** | Coordinator picks next peer sharing `notes` | Supervisor-style coordinator; peers share `notes` but do **not** hand off directly | Variable, bounded | `PeerDecision`, `notes: Annotated[list[str], operator.add]`, `network_turns >= 6` |

### 2. Control Primitives Trade-off Table: Conditional Edges vs. `Command()` vs. `Send()` (`14_command().ipynb`)
| Dimension | `add_conditional_edges()` | `Command(goto=..., update=...)` | `Send(node, payload)` |
| :--- | :--- | :--- | :--- |
| **State Update + Routing** | Separated (node updates state; separate routing fn reads state) | **Fused** in a single node return (`update` + `goto`) | Routing fn returns `list[Send]` with custom per-task payloads |
| **Fan-Out Count** | Routes to next node(s) based on static edge map | Typically **one** dynamic destination (`goto="billing_agent"`) | Dynamically spawns **$N$ parallel executions** of target node(s) |
| **HITL Resume Support** | No | **Yes** (`Command(resume=approved)`) | No |
| **Static Graph Visualization** | Declared via edge mapping dict | Declared via return type hint `-> Command[Literal[...]]` | Declared via `path_map=["worker"]` on `add_conditional_edges` |

### 3. Centralized vs. Decentralized Multi-Agent Control
- **Centralized (Supervisor & Coordinator-Guided Peer Network):** One central controller observes accumulated `worker_outputs` / `notes` after every step and decides who runs next or when to `FINISH`. Easy to audit and cap (`turns >= 6`), but every hop passes back through the central coordinator.
- **Decentralized (Swarm):** No permanent central supervisor—each agent (`math_agent`, `writer_agent`) owns `create_handoff_tool(...)` and directly transfers control when another specialist is needed, while `InMemorySaver` tracks `active_agent` per `thread_id`.
- **Hierarchical (Multi-Level Teams):** Top supervisor delegates to department subgraphs (`research_team`, `business_team`), which can themselves expand into 4-level hierarchies (CEO → Engineering/Ops Directors → Team Supervisors → Specialist Agents with domain tools).

---

## 3. Core Implementation Patterns

### Pattern 1: Subagents / Agent-as-Tool Delegation (`13_multiagentic-flow.ipynb` §2)
```python
from langchain.agents import create_agent
from langchain_core.tools import tool

research_subagent = create_agent(
    model=model, tools=[], name="research_subagent",
    system_prompt="You are a research specialist. Provide concise factual research.",
)
math_subagent = create_agent(
    model=model, tools=[], name="math_subagent",
    system_prompt="You are a math specialist. Solve calculations accurately.",
)


@tool
def ask_research_agent(task: str) -> str:
    """Delegate a research task to the research specialist."""
    # Context isolation: subagent receives ONLY the delegated task string
    result = research_subagent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


@tool
def ask_math_agent(task: str) -> str:
    """Delegate a mathematical task to the math specialist."""
    result = math_subagent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


main_delegation_agent = create_agent(
    model=model,
    tools=[ask_research_agent, ask_math_agent],
    system_prompt="You are the main coordinator. Delegate work to specialist tools and synthesize one clear answer.",
    name="main_coordinator",
)
```

### Pattern 2: Bounded Central Supervisor Loop (`13_multiagentic-flow.ipynb` §3)
```python
import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


class SupervisorDecision(BaseModel):
    next_agent: Literal["research_agent", "math_agent", "writer_agent", "FINISH"]
    instruction: str


class SupervisorState(TypedDict):
    task: str
    next_agent: str
    instruction: str
    worker_outputs: Annotated[list[str], operator.add]
    final_answer: str
    supervisor_turns: int


supervisor_router = model.with_structured_output(SupervisorDecision)


def supervisor(state: SupervisorState):
    turns = state.get("supervisor_turns", 0) + 1
    completed_work = "\n\n".join(state.get("worker_outputs", []))

    # Safety guard forces graceful termination instead of endless looping
    if turns >= 6 and completed_work:
        return {"next_agent": "FINISH", "instruction": "Max turns reached.", "supervisor_turns": turns}

    decision = supervisor_router.invoke(
        f"Task: {state['task']}\nCompleted work:\n{completed_work or 'None yet.'}\nChoose next_agent & instruction."
    )
    return {"next_agent": decision.next_agent, "instruction": decision.instruction, "supervisor_turns": turns}


# Graph wires every worker back to "supervisor", and "FINISH" -> "finish" -> END.
# Invoke with config={"recursion_limit": 20} as an engine-level kill switch.
```

### Pattern 3: Triage Handoff with `Command(goto=..., update=...)` (`13_multiagentic-flow.ipynb` §4 & `14_command().ipynb`)
```python
from typing import Literal
from langchain_core.messages import AIMessage
from langgraph.graph import END, MessagesState, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel


class HandoffDecision(BaseModel):
    target: Literal["billing_agent", "technical_agent"]
    reason: str


class HandoffState(MessagesState):
    active_agent: str


handoff_router_model = model.with_structured_output(HandoffDecision)


# Return annotation Command[Literal[...]] tells LangGraph the outgoing edges WITHOUT add_conditional_edges
def triage_handoff_agent(state: HandoffState) -> Command[Literal["billing_agent", "technical_agent"]]:
    latest = state["messages"][-1].content
    decision = handoff_router_model.invoke(f"Route to billing_agent or technical_agent:\n{latest}")
    return Command(
        goto=decision.target,
        update={
            "active_agent": decision.target,
            "messages": [AIMessage(content="Handoff reason: " + decision.reason)],
        },
    )


builder = StateGraph(HandoffState)
builder.add_node("triage", triage_handoff_agent)
builder.add_node("billing_agent", handoff_billing_agent)
builder.add_node("technical_agent", handoff_technical_agent)
builder.add_edge(START, "triage")
# No add_conditional_edges("triage", ...) needed — Command(goto=...) drives the transition!
builder.add_edge("billing_agent", END)
builder.add_edge("technical_agent", END)
handoff_graph = builder.compile()
```

### Pattern 4: Decentralized Swarm with `langgraph-swarm` (`13_multiagentic-flow.ipynb` §5)
```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph_swarm import create_handoff_tool, create_swarm

math_agent = create_agent(
    model=model,
    tools=[create_handoff_tool(agent_name="writer_agent", description="Transfer to writer for polished writing.")],
    system_prompt="You are a math specialist. Transfer to writer_agent for polished presentation.",
    name="math_agent",
)

writer_agent = create_agent(
    model=model,
    tools=[create_handoff_tool(agent_name="math_agent", description="Transfer to math specialist for calculations.")],
    system_prompt="You are a professional writer. Transfer to math_agent when calculations are needed.",
    name="writer_agent",
)

workflow = create_swarm([math_agent, writer_agent], default_active_agent="math_agent")
# Checkpointer + thread_id preserve which agent is currently active across turns
swarm_graph = workflow.compile(checkpointer=InMemorySaver())

result = swarm_graph.invoke(
    {"messages": [{"role": "user", "content": "Calculate 125 * 32 and present as a professional one-line answer."}]},
    config={"configurable": {"thread_id": "swarm_thread_1"}},
)
```

### Pattern 5: Hierarchical Team Subgraphs & Parallel `Send()` Collaboration (`13_multiagentic-flow.ipynb` §§6–7)
```python
import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel


# --- Pattern 6: Hierarchical Supervisor (Top Supervisor -> Team Subgraph) ---
class TopSupervisorDecision(BaseModel):
    team: Literal["research_team", "business_team"]


class HierarchicalState(TypedDict):
    task: str
    selected_team: str
    final_answer: str


def call_business_team(state: HierarchicalState):
    # Invokes compiled TeamState subgraph and maps team_output -> final_answer
    res = business_team_graph.invoke({"task": state["task"], "team_output": ""})
    return {"final_answer": res["team_output"]}


# --- Pattern 7: Parallel Collaboration with Send() ---
class AgentTask(BaseModel):
    role: Literal["research", "security", "business"]
    task: str


class AgentPlan(BaseModel):
    tasks: list[AgentTask]


class CollaborationState(TypedDict):
    user_task: str
    tasks: list[AgentTask]
    outputs: Annotated[list[str], operator.add]
    final_answer: str


def send_collaboration_workers(state: CollaborationState):
    return [
        Send("specialist_worker", {"role": item.role, "task": item.task})
        for item in state["tasks"]
    ]
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **"Role ≠ Agent" Architectural Trap (`13_multiagentic-flow.ipynb` Cells 26, 46, 70, 87):** Giving an LLM node a persona prompt (`"You are a technical support specialist"`) or creating a subagent with `tools=[]` creates a **specialized LLM worker**, not a truly autonomous agent. Genuine multi-agent systems equip specialists with domain tools (RAG, web search, SQL, APIs) and independent action-selection loops.
- **Mandatory `Command[Literal[...]]` Return Annotation (`13_multiagentic-flow.ipynb` Cell 82):** When a node routes via `Command(goto=...)` instead of `add_conditional_edges`, omitting `-> Command[Literal["billing_agent", "technical_agent"]]` hides the dynamic outgoing edges from static Mermaid diagrams (`show_graph`) and removes destination validation.
- **Dual Loop Guards & Empty-Output Edge Case (`13_multiagentic-flow.ipynb` Cells 60, 73, 160, 169):** Patterns 3 and 8 guard loops with `if supervisor_turns >= 6 and completed_work:` (and `if network_turns >= 6 and notes:`). If workers somehow return empty strings (leaving `completed_work` / `notes` falsy), that `and` guard will not trip—so always keep LangGraph's `config={"recursion_limit": 20}` as a hard engine-level kill switch (or drop the `and completed_work` requirement when forcing termination).
- **Swarm Requires Checkpointer, `thread_id` & `langgraph-swarm` (`13_multiagentic-flow.ipynb` Cells 2, 95, 101):** `create_swarm(...).compile(checkpointer=InMemorySaver())` relies on a checkpointer + `thread_id` to track `active_agent` across turns, and requires installing the optional package `langgraph-swarm` (`0.1.0` in this environment).
- **Subagent-as-Tool Context Isolation (`13_multiagentic-flow.ipynb` Cells 39–41):** Each `@tool` wrapper invokes its subagent with only `{"messages": [{"role": "user", "content": task}]}`. While this keeps subagent context windows clean and cheap, the coordinator **must** include all relevant prior constraints inside `task`, because subagents cannot see the coordinator's message history.
- **Observed Unused Field in Pattern 8 (`13_multiagentic-flow.ipynb` Cells 153, 160):** `PeerDecision` instructs the LLM to output `message: str`, but `peer_coordinator` only returns `next_agent` and `network_turns`—`decision.message` is discarded.
- **Coordinator-Guided Peer Network $\neq$ Pure Peer-to-Peer (`13_multiagentic-flow.ipynb` Cell 151):** Although Pattern 8 shares `notes` across `research_peer`, `analysis_peer`, and `writer_peer`, every peer unconditionally returns to `peer_coordinator` rather than handing off directly to another peer (unlike Swarm or `Command()` handoffs).
- **Hierarchical Demo Subgraphs (`13_multiagentic-flow.ipynb` Cells 107–108):** In Pattern 6, each team subgraph wraps a single node making two sequential `model.invoke()` calls (`research` → `writer`). In production, decompose each team subgraph into distinct nodes or tool-equipped ReAct sub-agents.

---

## 5. Active Recall Self-Check

1. **Why does the instructor say *"Role ≠ Agent"* for Pattern 1 (Router) and Pattern 2 (Subagents with `tools=[]`), and what makes Pattern 5 (Swarm) more genuinely multi-agent?**
   <details><summary>Answer</summary>
   Assigning a persona prompt (`"You are a billing specialist"`) without tools or an action-selection loop only creates a **specialized LLM worker** inside a developer-controlled workflow. In Pattern 5 (Swarm), *both* `math_agent` and `writer_agent` possess tools (`create_handoff_tool`) and autonomously decide at runtime whether to answer or transfer control to another agent.
   </details>

2. **Compare `add_conditional_edges()`, `Command(goto=..., update=...)`, and `Send(node, payload)`. When should you choose each?**
   <details><summary>Answer</summary>
   - **`add_conditional_edges()`:** Use for standard workflows where nodes update state and a separate routing function selects the next node from a static map.
   - **`Command(goto=..., update=...)`:** Use for **handoffs** (fusing state update + dynamic single-target routing inside one node) and for **resuming interrupted HITL graphs** (`Command(resume=...)`).
   - **`Send(node, payload)`:** Use for **dynamic parallel fan-out** (spawning $N$ runtime worker executions with custom per-worker payloads, merged via a reducer like `operator.add`).
   </details>

3. **In Pattern 4 (`build_handoff_graph`), there is no `add_conditional_edges("triage", ...)`. How does LangGraph know `triage` can transition to `billing_agent` or `technical_agent`, and what breaks if you omit the return type annotation?**
   <details><summary>Answer</summary>
   `triage_handoff_agent` declares the return type annotation `-> Command[Literal["billing_agent", "technical_agent"]]`. LangGraph inspects this annotation to validate destinations and render outgoing edges in Mermaid diagrams (`show_graph`); omitting it hides those edges from graph visualization and weakens static validation.
   </details>

4. **How do Supervisor (Pattern 3), Swarm (Pattern 5), and Coordinator-Guided Peer Network (Pattern 8) differ in control flow?**
   <details><summary>Answer</summary>
   - **Supervisor (Pattern 3):** A central supervisor repeatedly selects the next worker with an explicit `instruction`, reviews `worker_outputs`, and eventually routes to `FINISH`.
   - **Swarm (Pattern 5):** Fully decentralized—no central supervisor; agents directly transfer control to each other via `create_handoff_tool`, with `active_agent` persisted via a checkpointer.
   - **Coordinator-Guided Peer Network (Pattern 8):** Still centralized (supervisor-style)—peers read/append to shared `notes` but always return to `peer_coordinator` rather than handing off directly to peers.
   </details>

5. **In Pattern 2 (Subagents / Agent-as-Tool), a user specifies *"Format everything as a 3-bullet executive memo"* in Turn 1. In Turn 2, the coordinator calls `ask_writing_agent("Rewrite the RAG summary")`. Why might `writing_subagent` ignore the 3-bullet rule?**
   <details><summary>Answer</summary>
   Because `ask_writing_agent` invokes `writing_subagent` with only `{"messages": [{"role": "user", "content": task}]}`—completely isolated from the coordinator's prior thread messages. The coordinator must explicitly pass Turn 1's formatting constraint inside the `task` string.
   </details>

6. **Why do Patterns 3 and 8 combine a state turn counter (`supervisor_turns >= 6`) with `config={"recursion_limit": 20}`, and what is the subtle edge case in `if supervisor_turns >= 6 and completed_work:`?**
   <details><summary>Answer</summary>
   The application-level turn counter forces a **graceful** transition to the `finish` node (producing a usable `final_answer`), whereas `recursion_limit=20` is LangGraph's hard engine-level kill switch (raising `GraphRecursionError`). Because the guard includes `and completed_work`, if workers unexpectedly returned empty strings, the condition would stay `False` and fall through to `recursion_limit`.
   </details>

---

## 6. Visual / Handwritten Reference Files

- [`Class-50-27-sep-2026-handwrittennotes-updated-from-49-class.pdf`](../../Notes/Day%20-%2054%20Multiagentic%20flow/Class-50-27-sep-2026-handwrittennotes-updated-from-49-class.pdf) — **8 pages** (image-only handwritten whiteboard notes on multi-agent flows; `0` extractable text characters).
- [`Class-40-Handwritten-Notes-Agentic-AI.pdf`](../../Notes/Day%20-%2040%20Agentic%20AI%20and%20Multiagentic%20AI%20Introduction/Class-40-Handwritten-Notes-Agentic-AI.pdf) — **10 pages** (image-only handwritten intro notes on Agentic & Multi-Agent AI; `0` extractable text characters).
