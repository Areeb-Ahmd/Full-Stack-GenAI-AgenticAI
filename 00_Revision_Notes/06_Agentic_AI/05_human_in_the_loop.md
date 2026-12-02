# Module 06 — Agentic AI: Human-in-the-Loop (HITL) Workflows

## 1. Overview & Source Map

In sensitive operational domains (financial refunds, account deletions, policy overrides), an AI agent may **analyze** a request and **propose** a structured action (`ProposedAction`), but it must **never execute side effects autonomously**. **Human-in-the-Loop (HITL)** introduces an explicit authorization gate where execution pauses, surfaces the proposed action to a reviewer, and only commits side effects after human approval.

This submodule builds HITL across three progressive stages:
1. **Custom Python HITL** (`10_Human-in-Loop.ipynb` Part 1): Blocking `input()` gate between `with_structured_output(ProposedAction)` and `execute_action()`.
2. **Stateful LangGraph Pause/Resume** (`10_Human-in-Loop.ipynb` Part 2): Non-blocking `interrupt()` + `InMemorySaver` checkpointing + `Command(resume=approved)` tied to a `thread_id`.
3. **Decoupled Backend + Streamlit Control Desk** (`Human-in-the-loop-UI/HITL.py` + `app.py`): Production-shaped class encapsulation (`HITLWorkflow`) paired with a multi-rerun Streamlit approval workspace.

### Primary Sources Read (71 Notebook Cells + 549 Python Lines)
| # | File | Size | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [10_Human-in-Loop.ipynb](../../06_Agentic_AI/05_human_in_the_loop/10_Human-in-Loop.ipynb) | 71 cells (35 MD / 36 Code) | Part 1 custom Python HITL (`ProposedAction`, `ai_assistant`, `human_review`, `execute_action`, `run`) + Part 2 LangGraph HITL (`AgentState`, `analyze_request`, `human_approval` with `interrupt()`, `approval_router`, `execute_action`, `reject_action`, `InMemorySaver`, `Command(resume=approved)`) |
| 2 | [Human-in-the-loop-UI/HITL.py](../../06_Agentic_AI/05_human_in_the_loop/Human-in-the-loop-UI/HITL.py) | 175 lines (.py) | Encapsulated `HITLWorkflow` class owning `init_chat_model`, hardened `ProposedAction` (`amount: float = Field(default=0, ge=0)`), `InMemorySaver`, compiled `StateGraph`, `start_review(user_request, thread_id)` (extracting `__interrupt__[0].value`), and `resume_review(thread_id, approved)` |
| 3 | [Human-in-the-loop-UI/app.py](../../06_Agentic_AI/05_human_in_the_loop/Human-in-the-loop-UI/app.py) | 374 lines (.py) | Streamlit "HITL Control Desk" UI: 3-step banner (`Analyze` → `Review` → `Resolve`), `st.session_state` lifecycle, SHA-256 `credential_fingerprint` caching of `HITLWorkflow`, per-case `refund-{uuid4().hex}` `thread_id`, widget locking while paused, Approve/Reject resume triggers, and session history |

### Matching `Notes/` Folders Checked
- None (no dedicated `Notes/Day - X` folder maps to this submodule).

---

## 2. Conceptual Deep Dive

### Pause/Resume State Flow & UI Integration Architecture

```text
  [A] LANGGRAPH HITL PAUSE / RESUME GRAPH
  ───────────────────────────────────────
             START
               │
               ▼
       [analyze_request]  ──► LLM.with_structured_output(ProposedAction)
               │              writes: action, customer, amount, reason
               ▼
        [human_approval]  ──► calls interrupt({message, action, customer, amount, reason})
               │
    ═══════════╪═══════════════════════════════════════════════════════════
    ⏸️  PAUSED & CHECKPOINTED (InMemorySaver keyed by thread_id)
        graph.invoke(initial_state, config) returns result["__interrupt__"]
    ═══════════╪═══════════════════════════════════════════════════════════
               │  (seconds, hours, or days later)
               ▼
    graph.invoke(Command(resume=approved), config)  [SAME thread_id!]
               │  re-enters human_approval -> decision = approved -> {"approved": approved}
               ▼
        approval_router
         /           \
  (True) ▼           ▼ (False)
     [execute]    [reject]
         │           │
         ▼           ▼
        END         END

  [B] STREAMLIT CONTROL DESK (app.py) + HITLWorkflow (HITL.py)
  ────────────────────────────────────────────────────────────
  Rerun 1 (Submit):  workflow.start_review(text, thread_id)
                       ──► returns proposal dict from __interrupt__[0].value
                       ──► saves proposal & thread_id in st.session_state
                       ──► disables model / API key / text_area widgets

  Rerun 2 (Decide):  Approve or Reject button clicked
                       ──► workflow.resume_review(thread_id, approved=bool(approved))
                       ──► records entry in st.session_state.history
                       ──► clears proposal & thread_id, displays final_message
```

### Comparison / Trade-off Table: HITL Architectural Patterns
| Dimension | Custom Python HITL (`10_Human-in-Loop` Part 1) | LangGraph `interrupt()` (`10_Human-in-Loop` Part 2) | Decoupled Backend + Web UI (`HITL.py` + `app.py`) |
| :--- | :--- | :--- | :--- |
| **Waiting Mechanism** | Blocking `input()` holds the Python thread/process open | Non-blocking `interrupt()` halts graph & returns `__interrupt__` | Async human interaction across independent Streamlit reruns |
| **Max Wait Window** | Seconds/minutes (dies if terminal/process closes) | Hours/days (with persistent DB checkpointer) | Single browser session (`InMemorySaver`); hours/days once swapped to DB checkpointer |
| **State Storage** | Local Python variables on the call stack | Checkpointer keyed by `config["configurable"]["thread_id"]` | `HITLWorkflow` cached in `st.session_state.workflow` by `credential_fingerprint` |
| **Resume Mechanism** | Function returns `True`/`False` to `if approved:` | `graph.invoke(Command(resume=approved), config=config)` | `workflow.resume_review(thread_id, approved=decision)` |
| **Production Readiness** | Teaching / CLI prototype only | Core LangGraph engine primitive | Clean API/UI separation (swap `InMemorySaver` → `PostgresSaver` for multi-user prod) |

### Anatomy of `interrupt()` & `Command(resume=...)` Mechanics
1. **Structured Proposal First (`analyze_request`):** Binding `ProposedAction` with `Literal["refund", "reject", "manual_review"]` guarantees the LLM can never invent arbitrary side-effect commands. The node strictly populates `AgentState` (`action`, `customer`, `amount`, `reason`) and performs **no** external writes.
2. **Dynamic Pause (`interrupt(payload)`):** Inside `human_approval`, calling `interrupt({...})` immediately suspends graph execution, persists the checkpoint under `thread_id`, and returns a dict containing `"__interrupt__"` (a sequence of `Interrupt` objects whose `.value` holds the payload dictionary).
3. **Checkpoint Resume (`Command(resume=approved)`):** Invoking the compiled graph with `Command(resume=approved)` and the **exact same `thread_id`** loads the saved checkpoint and **re-executes `human_approval` from the top**, with `interrupt(...)` now returning `approved` instead of pausing. `human_approval` returns `{"approved": bool(decision)}`, and `approval_router` branches to `execute` or `reject`.

---

## 3. Core Implementation Patterns

### Pattern 1: Baseline Custom Python HITL (`10_Human-in-Loop.ipynb` Part 1)
```python
from typing import Literal
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

model = init_chat_model("google_genai:gemini-3.1-flash-lite", temperature=0)


class ProposedAction(BaseModel):
    action: Literal["refund", "reject", "manual_review"]  # Constrains allowed actions
    customer: str = Field(description="Customer ID")
    amount: float = Field(description="Refund amount")
    reason: str = Field(description="Reason for the proposed action")


structured_model = model.with_structured_output(ProposedAction)


def run_blocking_hitl(user_request: str):
    # 1. AI proposes only — never executes side effects
    proposal = structured_model.invoke(
        f"Analyze and propose an action (do not execute):\n{user_request}"
    )
    # 2. Blocking human gate (ties up the process while waiting)
    decision = input(f"Approve {proposal.action} of ₹{proposal.amount} for {proposal.customer}? (yes/no): ")
    # 3. Execute strictly after explicit approval
    if decision.strip().lower() == "yes":
        return f"Executed {proposal.action} for {proposal.customer} (₹{proposal.amount})."
    return "Action rejected by human."
```

### Pattern 2: LangGraph `StateGraph` with `interrupt()` & `Command(resume=...)` (`10_Human-in-Loop.ipynb` Part 2)
```python
from typing import Literal, TypedDict
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel


class ProposedAction(BaseModel):
    action: Literal["refund", "reject", "manual_review"]
    customer: str
    amount: float
    reason: str


class AgentState(TypedDict):
    user_request: str
    action: str
    customer: str
    amount: float
    reason: str
    approved: bool
    final_message: str


model = init_chat_model("google_genai:gemini-3.1-flash-lite", temperature=0)
structured_model = model.with_structured_output(ProposedAction)


def analyze_request(state: AgentState):
    result = structured_model.invoke(
        f"Analyze this request and propose one action (do not execute):\n{state['user_request']}"
    )
    return {
        "action": result.action,
        "customer": result.customer,
        "amount": result.amount,
        "reason": result.reason,
    }


def human_approval(state: AgentState):
    # Graph pauses here and checkpoints state under thread_id.
    # On resume, this node re-runs from the top and interrupt() returns Command.resume.
    decision = interrupt(
        {
            "message": "Please review the AI proposed action.",
            "action": state["action"],
            "customer": state["customer"],
            "amount": state["amount"],
            "reason": state["reason"],
        }
    )
    return {"approved": bool(decision)}


def approval_router(state: AgentState):
    return "execute" if state["approved"] else "reject"


def execute_action(state: AgentState):
    if state["action"] == "refund":
        msg = f"Refund of ₹{state['amount']} processed for {state['customer']}."
    elif state["action"] == "reject":
        msg = f"Request rejected for {state['customer']}."
    else:
        msg = f"Request for {state['customer']} sent for manual review."
    return {"final_message": msg}


def reject_action(state: AgentState):
    return {"final_message": "Action rejected by human reviewer."}


builder = StateGraph(AgentState)
builder.add_node("analyze", analyze_request)
builder.add_node("human_approval", human_approval)
builder.add_node("execute", execute_action)
builder.add_node("reject", reject_action)

builder.add_edge(START, "analyze")
builder.add_edge("analyze", "human_approval")
builder.add_conditional_edges("human_approval", approval_router, {"execute": "execute", "reject": "reject"})
builder.add_edge("execute", END)
builder.add_edge("reject", END)

# Checkpointer is REQUIRED for interrupt() + Command(resume=...)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "refund_thread_1"}}

# Step 1: Run until interrupt() pauses execution
paused = graph.invoke(
    {
        "user_request": "Customer CUST-101 received a damaged product. Please refund ₹5000.",
        "action": "", "customer": "", "amount": 0, "reason": "",
        "approved": False, "final_message": "",
    },
    config=config,
)
print(paused["__interrupt__"])

# Step 2: Resume later with the exact same thread_id
final_result = graph.invoke(Command(resume=True), config=config)
print(final_result["final_message"])
```

### Pattern 3: Encapsulated `HITLWorkflow` Backend for UI / API Integration (`Human-in-the-loop-UI/HITL.py`)
```python
from typing import Any, Literal
from langgraph.types import Command
from pydantic import BaseModel, Field


class ProposedAction(BaseModel):
    action: Literal["refund", "reject", "manual_review"]
    customer: str = Field(description="Customer name or customer ID")
    # Hardened over notebook version: defaults to 0 and forbids negative amounts
    amount: float = Field(default=0, ge=0, description="Refund amount, or 0 when not applicable")
    reason: str


class HITLWorkflow:
    """Clean start_review / resume_review facade over the compiled LangGraph."""

    def start_review(self, user_request: str, thread_id: str) -> dict[str, Any]:
        initial_state = {
            "user_request": user_request.strip(),
            "action": "", "customer": "", "amount": 0.0, "reason": "",
            "approved": False, "final_message": "",
        }
        result = self.graph.invoke(initial_state, config={"configurable": {"thread_id": thread_id}})
        interrupts = result.get("__interrupt__", ())
        if not interrupts:
            raise RuntimeError("The graph did not pause for human approval.")

        # Safely unwrap Interrupt.value regardless of LangGraph wrapper type
        first_interrupt = interrupts[0]
        payload = getattr(first_interrupt, "value", first_interrupt)
        if not isinstance(payload, dict):
            raise RuntimeError("The approval payload has an unexpected format.")
        return payload

    def resume_review(self, thread_id: str, approved: bool) -> dict[str, Any]:
        result = self.graph.invoke(
            Command(resume=approved),
            config={"configurable": {"thread_id": thread_id}},
        )
        if not result.get("final_message"):
            raise RuntimeError("The graph resumed without producing a final message.")
        return result
```

### Pattern 4: Streamlit Pause/Resume Session Management (`Human-in-the-loop-UI/app.py`)
```python
import hashlib
from uuid import uuid4
import streamlit as st
from HITL import HITLWorkflow


def credential_fingerprint(model_name: str, api_key: str) -> str:
    # Rebuild HITLWorkflow only when model or API key changes
    return hashlib.sha256(f"{model_name}:{api_key or 'environment'}".encode("utf-8")).hexdigest()


def get_workflow(model_name: str, api_key: str) -> HITLWorkflow:
    fp = credential_fingerprint(model_name, api_key)
    if st.session_state.get("workflow_fingerprint") != fp:
        st.session_state.workflow = HITLWorkflow(model_name=model_name, api_key=api_key or None)
        st.session_state.workflow_fingerprint = fp
    return st.session_state.workflow


# Lock model/key/request controls while a proposal is paused so InMemorySaver isn't recreated
is_paused = st.session_state.get("proposal") is not None

# On Analyze click: unique thread_id per review case
thread_id = f"refund-{uuid4().hex}"
proposal = get_workflow(model_name, api_key).start_review(request_text, thread_id)
st.session_state.thread_id = thread_id
st.session_state.proposal = proposal

# On Approve / Reject click: resume using the stored thread_id
result = get_workflow(model_name, api_key).resume_review(st.session_state.thread_id, approved=decision)
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Checkpointer + Matching `thread_id` Are Mandatory for `interrupt()`:** If you omit `checkpointer=...` when calling `builder.compile()`, or pass a different `thread_id` when calling `graph.invoke(Command(resume=...), config)`, LangGraph cannot locate the paused checkpoint and resume fails.
- **Node Re-Execution on Resume (No Side Effects Before `interrupt()`):** When `Command(resume=approved)` executes, LangGraph **re-runs the interrupted node (`human_approval`) from its first line** and substitutes `approved` as the return value of `interrupt(...)`. Keep LLM calls (`analyze`) and real side effects (`execute`) in separate nodes—never execute a payment, email, or DB write *before* `interrupt()` inside the same node, or it will fire twice.
- **`InMemorySaver` Does Not Survive Restarts or Multi-Worker Deployments (`10_Human-in-Loop.ipynb` & `HITL.py` Line 49):** Both files instantiate `InMemorySaver()`. Refreshing the browser (new Streamlit session), restarting the server, or routing a resume HTTP request to a different backend replica wipes or misses the paused thread. For real multi-hour/multi-day HITL approvals, swap `InMemorySaver()` for `SqliteSaver` (single-node) or `AsyncPostgresSaver` (production).
- **Why `app.py` Locks Sidebar Controls While Paused (`app.py` Lines 149–157, 187–194):** Because `InMemorySaver` lives inside `st.session_state.workflow`, changing `model_name` or `api_key` mid-review changes `credential_fingerprint()` and constructs a fresh `HITLWorkflow` with an empty checkpointer—orphaning the paused `thread_id`. Passing `disabled=st.session_state.proposal is not None` protects the active checkpoint until the reviewer clicks Approve, Reject, or *Start a fresh request*.
- **Observed Minor Code Quirks in `HITL.py`:**
  - **Unused import (Line 11):** `SecretStr` is imported from `pydantic` but never referenced (`api_key` is passed as a raw `str` into `model_kwargs`).
  - **Redundant `if/else` branch (Lines 72–75):** Both `if isinstance(result, dict):` and `else:` execute the identical line `proposal = ProposedAction.model_validate(result)`.
- **Schema Hardening (`10_Human-in-Loop.ipynb` Cell 28 vs. `HITL.py` Line 19):** The notebook's Part 2 `ProposedAction` defines bare `amount: float`, whereas `HITL.py` hardens it to `amount: float = Field(default=0, ge=0)` so non-monetary requests default cleanly and negative refund amounts are rejected at validation time.
- **Safely Unwrapping `result["__interrupt__"]` (`HITL.py` Lines 154–162):** `result.get("__interrupt__", ())` returns a tuple of `Interrupt` objects whose payload lives on `.value`. Always check that `interrupts` is non-empty and unwrap with `getattr(interrupts[0], "value", interrupts[0])` rather than assuming a plain dict.
- **Semantic Double-Negative on `"action": "reject"` (`10_Human-in-Loop.ipynb` Cell 40 & `HITL.py` Lines 97–113):** If the AI proposes `"action": "reject"` (e.g., an 8-month-old purchase outside return policy), clicking **Approve** executes `execute_action` → `"Request rejected for CUST-202."`, whereas clicking **Reject** executes `reject_action` → `"Action rejected by the human reviewer."` (meaning the human rejected the AI's *proposal to reject*). In production desks, label buttons clearly (*"Confirm AI Proposal"* vs. *"Override / Cancel"*) or let reviewers edit the proposed action before resuming.

---

## 5. Active Recall Self-Check

1. **Why does the Part 1 custom Python HITL loop (`ai_assistant` → `input()` → `execute_action`) break down in a real web application where a manager approves a ₹75,000 refund 6 hours later, and how does LangGraph solve this?**
   <details><summary>Answer</summary>
   In Part 1, `input()` blocks the Python call stack in memory while waiting for the human; HTTP requests time out, worker processes recycle, and state is lost. LangGraph's `interrupt()` immediately pauses execution and serializes the entire `AgentState` to a checkpointer keyed by `thread_id`, freeing the worker completely. Six hours later, a separate request calls `graph.invoke(Command(resume=approved), config)` with the same `thread_id` to continue from the exact checkpoint.
   </details>

2. **What happens inside `human_approval(state)` on the initial `graph.invoke(initial_state, config)` vs. the resumed `graph.invoke(Command(resume=True), config)`, and why is placing a side effect before `interrupt()` dangerous?**
   <details><summary>Answer</summary>
   On the initial call, `human_approval` runs up to `interrupt(payload)`, halts, checkpoints state, and returns `result["__interrupt__"]`. On resume, LangGraph **re-executes `human_approval` from the top**, and `interrupt(...)` immediately returns `True` instead of pausing. Any non-idempotent side effect (charging a card, sending an email, writing a row) placed *before* `interrupt()` in the same node would execute twice—always isolate side effects in a downstream node (`execute`) after approval.
   </details>

3. **A refund workflow pauses on `thread_id="refund_thread_1"`. Later, a bug in your API calls `graph.invoke(Command(resume=True), config={"configurable": {"thread_id": "refund_thread_2"}})`. What happens?**
   <details><summary>Answer</summary>
   The checkpointer finds no paused checkpoint under `"refund_thread_2"`, so the paused `"refund_thread_1"` workflow is never resumed (and the call fails or produces no `final_message`). Resume calls must supply the **exact same `thread_id`** that was paused.
   </details>

4. **In `Human-in-the-loop-UI/app.py`, why are the Gemini model selector and API key input explicitly disabled whenever `st.session_state.proposal is not None`?**
   <details><summary>Answer</summary>
   `app.py` caches `HITLWorkflow` (which owns `InMemorySaver()`) in `st.session_state.workflow` keyed by `credential_fingerprint(model_name, api_key)`. If the user changed the model or API key while a proposal was paused, `get_workflow()` would instantiate a brand-new `HITLWorkflow` with a fresh, empty `InMemorySaver()`, destroying the paused checkpoint for `st.session_state.thread_id`.
   </details>

5. **What does `result["__interrupt__"]` contain after `graph.invoke()` hits `interrupt(payload)`, and how does `HITLWorkflow.start_review()` safely extract the proposal dictionary?**
   <details><summary>Answer</summary>
   `result.get("__interrupt__", ())` contains a tuple/list of LangGraph `Interrupt` objects whose `.value` attribute holds the payload passed to `interrupt(...)`. `HITLWorkflow.start_review()` verifies `interrupts` is non-empty, unwraps `payload = getattr(interrupts[0], "value", interrupts[0])`, and validates `isinstance(payload, dict)` before returning it to the UI.
   </details>

6. **Why is `HITL.py`'s `InMemorySaver()` adequate for a single-user local Streamlit demo but unsafe for a production support desk, and what should replace it?**
   <details><summary>Answer</summary>
   `InMemorySaver()` stores checkpoints only in process RAM: a browser refresh (new Streamlit session), server restart, or multi-replica load balancer loses access to paused threads. Production HITL workflows should replace `InMemorySaver()` with a persistent database-backed checkpointer such as `SqliteSaver` (lightweight single-node) or `AsyncPostgresSaver` (multi-user production).
   </details>

---

## 6. Visual / Handwritten Reference Files

- None — no matching `Notes/Day - X` folder or image-only/handwritten PDF exists for `06_Agentic_AI/05_human_in_the_loop` (`0` image-only PDFs skipped).
