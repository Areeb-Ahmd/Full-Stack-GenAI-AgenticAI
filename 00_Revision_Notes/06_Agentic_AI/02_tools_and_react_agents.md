# Module 06 — Agentic AI: Tool Engineering & ReAct Agents

## 1. Overview & Source Map

**Tools** give LLMs dynamic external capabilities (calculators, web search, document retrievers, databases, and remote MCP servers), while **ReAct (Reasoning + Acting)** closes the cyclic loop between LLM decision-making and local tool execution. This module covers the full tool-engineering spectrum—from `@tool` + Pydantic validation, `ToolRuntime`, `BaseTool`, `BaseToolkit`, `create_retriever_tool()`, and **MCP** adapters—and then builds two complete LangGraph ReAct architectures: a **native tool-calling ReAct agent** (`bind_tools` + `ToolNode` + `tools_condition`) and a **deterministic Pydantic `TOOL_REGISTRY` planner**.

### Primary Sources Read (158 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [02_tool_engineering.ipynb](../../06_Agentic_AI/02_tools_and_react_agents/02_tool_engineering.ipynb) | 120 (29 / 91) | Node vs. Tool architecture, 12-method priority matrix, `@tool`, Pydantic `args_schema`, `parse_docstring`, async tools, `ToolRuntime`, `Tool`/`StructuredTool`/`BaseTool`, `create_retriever_tool`, `BaseToolkit`, `TavilySearch`, `bind_tools`, `ToolNode`, `FastMCP` + `MultiServerMCPClient` |
| 2 | [03_ReAct_agent_with_tool_calling.ipynb](../../06_Agentic_AI/02_tools_and_react_agents/03_ReAct_agent_with_tool_calling.ipynb) | 38 (15 / 23) | ReAct loop (`MessagesState` + `bind_tools` + `ToolNode` + `tools_condition`), `AIMessage.tool_calls` anatomy, and Deterministic ReAct via `NextAction` Pydantic schema + `TOOL_REGISTRY` |

### Matching `Notes/` Folders Checked
- None (no dedicated `Notes/Day - X` folder maps to this submodule).

---

## 2. Conceptual Deep Dive

### Core Architectural Flows

```text
  [A] HYBRID PRODUCTION NODE vs. TOOL ARCHITECTURE
  ────────────────────────────────────────────────
  START ──► [LLM Agent Node] ◄──► [Calculator / Web Search / Retriever Tools]
                   │
                   ▼
         [Quality Validator Node]  (Deterministic Mandatory Guardrail)
                   │
                   ▼
          [Final Answer Node] ──► END

  [B] NATIVE TOOL-CALLING ReAct LOOP           [C] DETERMINISTIC PYDANTIC TOOL_REGISTRY
  ──────────────────────────────────           ────────────────────────────────────────
               START                                            START
                 │                                                │
                 ▼                                                ▼
       [llm_node (bind_tools)]                    [Planner Node (with_structured_output)]
                 │                                                │
          tools_condition                                  planner_router
           /           \                                    /          \
   (YES)  ▼             ▼  (NO)                  (execute) ▼            ▼ (finish)
     [ToolNode]        END                         [Tool Executor]  [Final Node]
         │                                         (TOOL_REGISTRY)  (trusts last_result)
         └──► ToolMessage ──► llm_node                     │            │
                                                           └──► Planner └──► END
```

---

### 2.1 Tool Anatomy & The Node vs. Tool Diagnostic (`02_tool_engineering.ipynb` §§11–15)

Every tool exposes **4 components**: **(1) Name**, **(2) Description** *(teaches the LLM when/why to pick it)*, **(3) Input Schema** *(JSON Schema)*, and **(4) Actual Functionality** *(your Python code)*.

> **Crucial Rule:** The LLM **never** executes Python code. It only selects a tool name and JSON arguments (`AIMessage.tool_calls`); your application / `ToolNode` executes the function and feeds back a `ToolMessage`.

- **Node vs. Tool Diagnostic:**
  - **Use a Graph Node** when your workflow must **guarantee IF and WHEN** the step runs (safety guardrails, audit logging, output formatting, retries).
  - **Use an Agent Tool** when the **LLM should dynamically decide** whether the capability is needed based on user intent (calculator, web search, DB/retriever, weather API). Converting 50+ capabilities into Tools avoids unmaintainable combinatorial router graphs.

---

### 2.2 Master Priority Matrix for Tool Creation (`02_tool_engineering.ipynb` §§2–10, 13–14)

| Priority | Method | When to Use / Key Behavior |
| :---: | :--- | :--- |
| ⭐⭐⭐⭐⭐ | **`@tool`** | Default for custom Python functions; infers `.name`, `.description` (from docstring), and `.args`. Supports `@tool("custom_name", description=..., return_direct=True)` (`return_direct=True` returns tool output directly to the user without another LLM pass). |
| ⭐⭐⭐⭐⭐ | **`@tool(args_schema=BaseModel)`** | Complex/validated business inputs. Without a schema, `multiply_with_options("areeb", 7)` silently repeats strings; with Pydantic `args_schema`, invalid types raise `ValidationError` before function execution. |
| ⭐⭐⭐⭐ | **`@tool(parse_docstring=True)`** | Auto-extracts argument descriptions from Google/NumPy `Args:` docstrings without writing a separate Pydantic class. |
| ⭐⭐⭐⭐ | **`async @tool`** | Non-blocking API/DB/network calls (`async def` invoked via `await tool.ainvoke(...)`). |
| ⭐⭐⭐⭐ | **`create_retriever_tool()`** | Exposes any `BaseRetriever` as a tool for Agentic RAG. |
| ⭐⭐⭐⭐ | **Prebuilt Integrations & `BaseToolkit`** | Ready-made tools (`TavilySearch`) or factory classes subclassing `BaseToolkit.get_tools()`. |
| ⭐⭐⭐⭐ | **MCP (`FastMCP` + `MultiServerMCPClient`)** | Remote or shared enterprise tools across microservices; `to_fastmcp()` converts LangChain tools back to FastMCP. |
| ⭐⭐⭐ | **`ToolRuntime`** | Tool needs live LangGraph state (`runtime.state["question"]`) inside `ToolNode` without exposing internal state keys to the LLM. |
| ⭐⭐⭐ | **`runnable.as_tool()`** | Wrap an existing LCEL chain/Runnable as a callable tool. |
| ⭐⭐ | **`StructuredTool` / `BaseTool`** | Imperative multi-arg wrapper (`StructuredTool.from_function`) or OOP enterprise subclass (`BaseTool` with `_run`/`_arun`). |
| ⭐ | **`Tool(...)` / Raw JSON Schemas** | Single-string legacy wrappers or provider-level `convert_to_openai_tool` schema binding. |

- **`bind_tools()` vs. `ToolNode`:** `llm.bind_tools(tools)` only teaches the LLM to emit `AIMessage.tool_calls`; **`ToolNode(tools)`** executes those calls and appends `ToolMessage` results to `MessagesState`.

---

### 2.3 ReAct Agents: Native Tool Calling vs. Deterministic `TOOL_REGISTRY` (`03_ReAct_agent_with_tool_calling.ipynb`)

#### How `tools_condition` & `AIMessage` Work Under the Hood (§8)
- When an LLM wants a tool, it returns `AIMessage(content="", tool_calls=[{"name": "...", "args": {...}, "id": "...", "type": "tool_call"}])` with `finish_reason="tool_calls"`.
- **`tools_condition`** inspects the last message in `state["messages"]`: if `hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0`, it returns `"tools"`; once all tool calls finish and the LLM emits a normal answer (`tool_calls=[]`), it returns `"__end__"`.
- In `llm_node`, `[SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]` prepends instructions cleanly at inference time without duplicating system prompts into `MessagesState`.

#### Native Tool-Calling ReAct vs. Deterministic Pydantic `TOOL_REGISTRY` (§§6–9)
| Dimension | Native Tool-Calling ReAct (`bind_tools` + `ToolNode`) | Deterministic Planner (`NextAction` + `TOOL_REGISTRY`) |
| :--- | :--- | :--- |
| **State Schema** | Built-in `MessagesState` (`add_messages` reducer) | Custom `AgentState(TypedDict, total=False)` (`history`, `last_result`, `steps`) |
| **Tool Selection** | Provider-native `llm.bind_tools(tools)` → `AIMessage.tool_calls` | `llm.with_structured_output(NextAction)` (`action: Literal[..., "finish"]`) |
| **Execution** | Prebuilt `ToolNode(tools)` + `tools_condition` | Custom `tool_executor_node` looking up `TOOL_REGISTRY[action]` |
| **Arg Mapping** | Automatic per-tool JSON schema (scales easily) | Manual arg mapping (`if action == "power": ... else: ...`) |
| **Error Handling** | `ToolNode` catches errors and returns error `ToolMessage` | Crashes graph unless manually wrapped in `try/except` |
| **Final Answer Trust** | LLM formats final answer from `ToolMessage` history | `final_node` returns `state["last_result"]` (trusts Python tool output, not LLM math!) |
| **Best For** | General multi-tool agents, parallel calls, dynamic schemas | Strict step-by-step enterprise planners needing auditable state & guaranteed tool results |

---

## 3. Core Implementation Patterns

### Pattern A: High-Priority Tool Creation Patterns (`02_tool_engineering.ipynb`)
```python
import asyncio
from typing import Type
from pydantic import BaseModel, Field
from langchain_core.tools import tool, BaseTool, BaseToolkit, create_retriever_tool

# 1. @tool + Pydantic args_schema (rejects invalid types with ValidationError before running)
class CalculatorInput(BaseModel):
    a: int = Field(description="First integer")
    b: int = Field(description="Second integer")

@tool(args_schema=CalculatorInput)
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

# 2. Auto-generate parameter descriptions from Google-style docstring Args:
@tool(parse_docstring=True)
def search_docs(query: str, limit: int) -> str:
    """Search documents.

    Args:
        query: Search query entered by the user.
        limit: Maximum number of results.
    """
    return f"Searching for '{query}' (limit={limit})"

# 3. Async tool for non-blocking network/DB calls (invoke via await get_data_async.ainvoke(...))
@tool
async def get_data_async(url: str) -> str:
    """Fetch data asynchronously."""
    await asyncio.sleep(0.1)
    return f"Data from {url}"

# 4. Enterprise OOP BaseTool subclass & Retriever Tool
class MySearchTool(BaseTool):
    name: str = "my_search"
    description: str = "Search my custom database."
    args_schema: Type[BaseModel] = CalculatorInput  # Replace with domain schema
    def _run(self, a: int, b: int) -> str:
        return f"Result: {a + b}"

retriever_tool = create_retriever_tool(demo_retriever, name="search_company_docs", description="Search internal docs.")
```

### Pattern B: Reading Live Graph State Inside a Tool via `ToolRuntime` (`02_tool_engineering.ipynb` Cells 35–43)
```python
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, ToolRuntime

class RuntimeState(MessagesState):
    question: str

@tool
def read_question_from_runtime(runtime: ToolRuntime) -> str:
    """Read the current question directly from LangGraph state (hidden from LLM args)."""
    return runtime.state["question"]

# Register inside ToolNode; ToolNode injects `runtime` automatically when executing the tool call
builder = StateGraph(RuntimeState)
builder.add_node("tools", ToolNode([read_question_from_runtime]))
```

### Pattern C: Multi-Server MCP Client & `to_fastmcp` (`02_tool_engineering.ipynb` Cells 105–115)
```python
import sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import to_fastmcp

# Connect to multiple local FastMCP stdio servers and load all remote tools as LangChain tools
multi_client = MultiServerMCPClient({
    "addition": {"transport": "stdio", "command": sys.executable, "args": [str(Path("demo_mcp_add_server.py").resolve())]},
    "multiplication": {"transport": "stdio", "command": sys.executable, "args": [str(Path("demo_mcp_multiply_server.py").resolve())]},
})
mcp_tools = await multi_client.get_tools()
tool_map = {t.name: t for t in mcp_tools}
res = await tool_map["remote_add"].ainvoke({"a": 5, "b": 6})

# Bidirectional conversion: expose an existing LangChain @tool on a FastMCP server
fastmcp_tool = to_fastmcp(multiply)
```

### Pattern D: Native Tool-Calling ReAct Agent (`03_ReAct_agent_with_tool_calling.ipynb` Cells 5–30)
```python
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
llm_with_tools = llm.bind_tools(tools)  # tools = [add, multiply, subtract, divide, power]

def llm_node(state: MessagesState):
    # Prepend SystemMessage per call so it isn't duplicated inside persisted MessagesState
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    return {"messages": [llm_with_tools.invoke(messages)]}

workflow = StateGraph(MessagesState)
workflow.add_node("llm_node", llm_node)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "llm_node")
workflow.add_conditional_edges("llm_node", tools_condition, {"tools": "tools", END: END})
workflow.add_edge("tools", "llm_node")  # Cyclic Observation -> Reasoning loop

app = workflow.compile()
result = app.invoke({"messages": [HumanMessage(content="Add 25 and 15, then multiply by 4.")]})
```

### Pattern E: Deterministic ReAct Agent via `NextAction` + `TOOL_REGISTRY` (`03_ReAct_agent_with_tool_calling.ipynb` Cell 38)
```python
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

TOOL_REGISTRY = {"add": add, "multiply": multiply, "subtract": subtract, "divide": divide, "power": power}

class NextAction(BaseModel):
    action: Literal["add", "multiply", "subtract", "divide", "power", "finish"]
    x: float | None = Field(default=None, description="First argument (base for power).")
    y: float | None = Field(default=None, description="Second argument (exponent for power).")
    reason: str
    final_answer: float | None = None

planner_model = llm.with_structured_output(NextAction)

class AgentState(TypedDict, total=False):
    question: str; action: str; x: float; y: float; reason: str
    last_result: float; final_answer: float; history: list[dict]; steps: int

def planner_router(state: AgentState) -> Literal["execute", "finish"]:
    return "finish" if state["action"] == "finish" else "execute"

def tool_executor_node(state: AgentState):
    action = state["action"]
    args = {"base": state["x"], "exponent": state["y"]} if action == "power" else {"a": state["x"], "b": state["y"]}
    res = TOOL_REGISTRY[action].invoke(args)
    history = state.get("history", []).copy()  # Copy list before appending to avoid in-place mutation
    history.append({"tool": action, "args": args, "result": res})
    return {"last_result": float(res), "history": history, "steps": state.get("steps", 0) + 1}

def final_node(state: AgentState):
    # Trust the actual executed Python tool result, NOT an LLM-computed answer
    return {"final_answer": state.get("last_result")}

wf = StateGraph(AgentState)
wf.add_node("planner", planner_node); wf.add_node("tool_executor", tool_executor_node); wf.add_node("final", final_node)
wf.add_edge(START, "planner")
wf.add_conditional_edges("planner", planner_router, {"execute": "tool_executor", "finish": "final"})
wf.add_edge("tool_executor", "planner")
wf.add_edge("final", END)
app = wf.compile()
# result = app.invoke({"question": q, "history": [], "steps": 0}, config={"recursion_limit": 20})
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Unvalidated tools fail silently (`02_tool_engineering.ipynb` Cell 18 vs. Cell 25):** Without type hints or Pydantic `args_schema`, `multiply_with_options.invoke({"a": "areeb", "b": 7})` silently returns `"areebareeb..."` instead of rejecting bad types with `ValidationError`.
- **`bind_tools()` ≠ execution (`02_tool_engineering.ipynb` Cells 75–85):** Binding a Pydantic class or `TypedDict` lets the model emit `AIMessage.tool_calls`, but provides no Python implementation—you must still execute via `ToolNode` or a custom executor.
- **MCP notebook bugs (`02_tool_engineering.ipynb` Cells 102 & 104):**
  - Cell 102 calls `mcp.run(transport="stdio")` directly inside Jupyter, blocking the kernel indefinitely waiting on stdin/stdout.
  - Cell 104 writes `mcp_server_path.write_text(mcp_server_code, ...)` where `mcp_server_code` is never defined (`NameError`—Cell 111 fixes this by writing inline strings for `server_1` and `server_2`).
- **Duplicate Pydantic fields (`02_tool_engineering.ipynb` Cell 56):** `MultiplyInputTest2` declares `a: int` and `b: int` twice (copy-paste artifact).
- **Division-by-zero crash in manual `tool_executor_node` (`03_ReAct_agent_with_tool_calling.ipynb` Cell 38):** `ToolNode` automatically catches exceptions like `divide`'s `ValueError("Division by zero is not allowed.")` and returns an error `ToolMessage` so the LLM can recover; `tool_executor_node` calls `selected_tool.invoke(arguments)` without `try/except`, crashing the entire graph on `b == 0`.
- **Brittle manual argument routing & overwritten test prompt (`03_ReAct_agent_with_tool_calling.ipynb`):** `tool_executor_node` hardcodes `if action == "power": ... else: ...` (doesn't scale to heterogeneous tool schemas), and Cells 27–29 overwrite `question` three times before invoking in Cell 30.
- **Cyclic loop & state safety:** Always pass `config={"recursion_limit": 20}` on cyclic ReAct graphs, copy `state.get("history", []).copy()` before appending, and prepend `SystemMessage` inside `llm_node` rather than appending it repeatedly to `MessagesState`.

---

## 5. Active Recall Self-Check

1. **Using the Node vs. Tool diagnostic, classify each capability as a Graph Node or an Agent Tool: (a) Mandatory PII redaction before returning output, (b) Live stock-price lookup, (c) Audit log writer, (d) Internal HR policy retriever.**
   <details><summary>Answer</summary>
   **(a) PII redaction** and **(c) Audit log writer** → **Graph Nodes** (must run deterministically every single time without relying on LLM discretion). **(b) Stock-price lookup** and **(d) HR policy retriever** → **Agent Tools** (the LLM dynamically decides whether they are needed based on the user's prompt).
   </details>

2. **Why did `multiply_with_options.invoke({"a": "areeb", "b": 7})` succeed unexpectedly in `02_tool_engineering.ipynb`, whereas `multiply` with `args_schema=CalculatorInputTest` raised a `ValidationError`? When would you use `@tool(parse_docstring=True)` instead?**
   <details><summary>Answer</summary>
   `multiply_with_options(a, b)` had no type annotations or `args_schema`, so Python evaluated `"areeb" * 7` as string repetition. Binding `args_schema=CalculatorInputTest` enforces strict `int` validation before function logic runs. Use `@tool(parse_docstring=True)` when type hints suffice and you want parameter descriptions auto-extracted from Google/NumPy `Args:` docstrings without writing a separate Pydantic class.
   </details>

3. **Your tool needs to read the active user's `question` or `user_id` from LangGraph state, but you do NOT want the LLM to pass or spoof it as a tool argument. How do you implement this?**
   <details><summary>Answer</summary>
   Accept `runtime: ToolRuntime` (from `langgraph.prebuilt`) as a parameter on your `@tool` function and read `runtime.state["question"]` (or `runtime.state["user_id"]`). `ToolNode` injects `runtime` automatically at execution time while hiding it from the LLM's JSON input schema.
   </details>

4. **Trace how `tools_condition` routes execution in a ReAct graph for `"Add 25 and 15, then multiply the result by 4."`**
   <details><summary>Answer</summary>
   `llm_node` emits `AIMessage(tool_calls=[{"name": "add", "args": {"a": 25, "b": 15}}])` → `tools_condition` sees `len(tool_calls) > 0` and routes to `"tools"` → `ToolNode` executes `add(25, 15)` and appends `ToolMessage("40.0")` → edge returns to `llm_node` → LLM calls `multiply(40.0, 4)` → `ToolNode` returns `ToolMessage("160.0")` → `llm_node` returns final `AIMessage(content="160.0", tool_calls=[])` → `tools_condition` returns `"__end__"`.
   </details>

5. **When should you choose the Deterministic Pydantic `TOOL_REGISTRY` pattern over native `bind_tools` + `ToolNode`, and why does `final_node` return `state["last_result"]` instead of `decision.final_answer`?**
   <details><summary>Answer</summary>
   Choose the **Deterministic `TOOL_REGISTRY`** pattern when you need strict schema-enforced single-step planning, explicit audit history (`state["history"]`), and zero reliance on provider-specific tool-calling quirks. `final_node` returns `state["last_result"]` so the user gets the **actual Python-executed calculation**, never a hallucinated or mis-transcribed LLM number.
   </details>

6. **Spot two concrete bugs in `02_tool_engineering.ipynb`'s MCP section and one resilience gap in `03_ReAct_agent_with_tool_calling.ipynb`'s `tool_executor_node`.**
   <details><summary>Answer</summary>
   In `02_tool_engineering.ipynb`: Cell 102 calls `mcp.run(transport="stdio")` inside Jupyter (blocking the kernel), and Cell 104 references an undefined variable `mcp_server_code` (`NameError`). In `03_ReAct_agent_with_tool_calling.ipynb`: `tool_executor_node` calls `selected_tool.invoke(arguments)` without `try/except`, so `divide(x, 0)` crashes the graph instead of returning an error message like `ToolNode` does.
   </details>

---

## 6. Visual / Handwritten Reference Files

- No matching `Notes/Day - X` folder exists for `02_tools_and_react_agents` (`0` image-only PDFs skipped).
