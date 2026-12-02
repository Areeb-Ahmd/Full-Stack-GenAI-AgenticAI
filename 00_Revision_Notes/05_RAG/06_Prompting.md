# Module 05 — RAG: Prompt Engineering & Prompt Management

## 1. Overview & Source Map

**Prompting** is the control and grounding layer of a RAG pipeline (`Retrieved Context + User Query → Prompt Template → LLM → Output Parser → Final Answer`): it enforces grounding boundaries, persona, output format, and refusal behavior so the LLM uses retrieved evidence instead of hallucinating. This module progresses from **prompt anatomy & shot-based prompting** → LangChain template types (`PromptTemplate` vs. `ChatPromptTemplate`) → dynamic **Jinja2** conditionals and loops → externalized **JSON prompt registries** (`prompts.json` vs. `prompt.json`) → centralized team prompt management via **LangSmith Hub**.

### Primary Sources Read (73 Notebook Cells + 2 JSON Prompt Registries)
| # | Source | Size / Cells | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [prompting.ipynb](../../05_RAG/06_Prompting/prompting.ipynb) | 73 cells (22 MD / 51 Code) | Prompt anatomy, Zero/One/Few-Shot, `PromptTemplate` vs. `ChatPromptTemplate`, Jinja2 (`{% if %}`, `{% for %}`), JSON prompt loading (`load_prompt`), LangSmith Hub (`push_prompt` / `pull_prompt`) |
| 2 | [prompts.json](../../05_RAG/06_Prompting/prompts.json) | 9 lines | Simple flat `{name: f-string}` prompt dictionary (`rag_prompt`, `summary_prompt`, `classification_prompt`, `code_review_prompt`) |
| 3 | [prompt.json](../../05_RAG/06_Prompting/prompt.json) | 61 lines | Structured versioned Jinja2 role-message registry (`version`, `template_format: "jinja2"`, `messages: [{role, template}]`) for `rag_prompt`, `summarization_prompt`, `classification_prompt`, `code_review_prompt` |

### Matching `Notes/` Folder Checked
- `Notes/Day - 38 Prompting/` → *(currently empty directory; `0` files)*

---

## 2. Conceptual Deep Dive

### Prompt Engineering & Management Maturity Flow

```text
  STAGE 1: Inline Static          STAGE 2: Dynamic Logic          STAGE 3: Local Registry        STAGE 4: Centralized Hub
  ──────────────────────          ──────────────────────          ───────────────────────        ────────────────────────
  PromptTemplate /                template_format="jinja2"        prompt.json                    LangSmith Hub
  ChatPromptTemplate              ├── {{ variable }}              ├── rag_prompt (v1.0.0)        ├── client.push_prompt()
  └── Simple {var}                ├── {% if %} / {% elif %}       ├── summarization_prompt       └── client.pull_prompt()
      substitution only           └── {% for item in list %}      ├── classification_prompt          (team versioning,
                                                                  └── code_review_prompt              no code redeploy)
                                                                            │
                                                                            ▼  load_prompt(name)
                                                                    ChatPromptTemplate
           │                               │                                │                               │
           └───────────────────────────────┴────────────────────────────────┴───────────────────────────────┘
                                                           │
                                                           ▼
                               LCEL Chain:  prompt | ChatGoogleGenerativeAI | OutputParser
                                                           │
                                                           ▼
                                                    Final Response
```

---

### 2.1 Prompt Anatomy & Shot-Based Prompting (`prompting.ipynb` §§1–2)

A **prompt** is the complete input given to an LLM to direct behavior and output structure.

| Component | Role | Example |
| :--- | :--- | :--- |
| **Instruction** | Core task command | *"Summarize the following customer feedback."* |
| **Question** | Specific inquiry to answer | *"What are the main issues reported by customers?"* |
| **Context** | Background info or retrieved RAG chunks | *"Feedback collected from food delivery app users."* |
| **Examples** | In-context input → output demonstrations | *`"Delivery late"` → `"Delivery Issue"`* |
| **Constraints** | Hard boundaries & negative rules | *"Use only supplied context. Under 100 words."* |
| **Output Format** | Explicit structural specification | *"Return as: 1. Issue 2. Frequency 3. Explanation"* |

- **Shot-Based Strategies:**
  - **Zero-Shot (`0` examples):** Relies purely on pre-trained knowledge (`Classify sentiment: "The service was excellent."`).
  - **One-Shot (`1` example):** Demonstrates the expected format/pattern once before the target input.
  - **Few-Shot (`N` examples):** Supplies multiple diverse examples (e.g., Positive, Negative, Neutral) to stabilize classification or formatting on nuanced tasks.

---

### 2.2 `PromptTemplate` vs. `ChatPromptTemplate` (`prompting.ipynb` §3)

| Feature | `PromptTemplate` | `ChatPromptTemplate` |
| :--- | :--- | :--- |
| **Output Type** | Single monolithic string (`.to_string()`) | Structured role message list: `SystemMessage`, `HumanMessage`, `AIMessage` (`.to_messages()`) |
| **Target Models** | Text-completion models (or simple single-string prompts) | Modern chat / instruct models (`ChatGoogleGenerativeAI`, etc.) |
| **Role Separation** | None | Explicit `("system", ...)` persona/grounding rules vs. `("human", ...)` user query & context |

---

### 2.3 Standard f-string vs. Dynamic Jinja2 Templating (`prompting.ipynb` §4)

Passing `template_format="jinja2"` upgrades both `PromptTemplate` and `ChatPromptTemplate` from static `{variable}` substitution to runtime logic:
- **Variables:** `{{ topic }}`, `{{ audience }}`, `{{ context }}`.
- **Conditionals (`{% if %}` / `{% elif %}` / `{% else %}`):** Adapt tone/depth (`level == "beginner"` vs. `"advanced"`), toggle optional sections (`{% if include_example %}`), customize by user tier (`user_type == "premium"`), or switch output format (`output_format == "json"` vs. Markdown) without duplicating template files.
- **Loops (`{% for %}`):** Dynamically inject variable-length enterprise rules (`{% for rule in rules %}- {{ rule }}{% endfor %}`) into the `system` prompt or allowed label lists (`{% for category in categories %}`) into `classification_prompt`.

---

### 2.4 Externalized JSON Prompt Management (`prompts.json` vs. `prompt.json`, §5)

Hardcoding prompt strings inside Python modules mixes business copy with application code. The module shows two JSON externalization tiers:
1. **`prompts.json` (Flat String Map):** `{"rag_prompt": "Answer ... Context: {context} ..."}` — quick Python `str.format(...)`, but lacks role separation, version metadata, and Jinja2 logic.
2. **`prompt.json` (Versioned Multi-Role Registry):** Each prompt entry stores `"version"`, `"template_format": "jinja2"`, and `"messages": [{"role": "system"|"human", "template": "..."}]`. A single `load_prompt(prompt_name)` helper reads the JSON, builds a `ChatPromptTemplate.from_messages(messages, template_format=...)`, and plugs directly into `prompt | model`.

---

### 2.5 Centralized Prompt Management via LangSmith Hub (`prompting.ipynb` §6)

For multi-developer production teams, **LangSmith Hub** (`from langsmith import Client`) centralizes prompt storage, commit history, collaboration, and runtime fetching:
- `client.push_prompt("ai-teaching-prompt", object=prompt)` publishes and versions a LangChain prompt object.
- `client.pull_prompt("ai-teaching-prompt")` pulls the prompt at runtime so prompt updates can be rolled out without editing or redeploying application code.

---

### Master Comparison & Decision Matrix

| Approach | Dynamic Logic (`if`/`for`) | Role Separation | Versioning & Collaboration | Needs Code Redeploy? | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Inline f-string (`PromptTemplate` / `ChatPromptTemplate`)** | No | Optional (`ChatPromptTemplate`) | Git only (mixed in `.py`) | Yes | Quick prototypes & simple static prompts |
| **Inline Jinja2 (`template_format="jinja2"`)** | **Yes** | **Yes** | Git only (mixed in `.py`) | Yes | Dynamic rules/tiers/formats in single-dev apps |
| **Local `prompt.json` + `load_prompt()`** | **Yes** | **Yes** | Explicit `version` + Git | Config/redeploy | Clean multi-prompt repos decoupling copy from Python |
| **LangSmith Hub (`push_prompt` / `pull_prompt`)** | **Yes** | **Yes** | **Built-in commits & team UI** | **No** (pulled at runtime) | Production teams iterating & evaluating prompts independently of code releases |

---

## 3. Core Implementation Patterns

### Pattern A: `PromptTemplate` vs. `ChatPromptTemplate` in LCEL (Cells 5–16)
```python
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# 1. Single-string PromptTemplate
text_prompt = PromptTemplate.from_template(
    "You are an AI instructor. Explain {topic} to {audience} under {word_limit} words."
)

# 2. Multi-role ChatPromptTemplate (preferred for chat models & RAG grounding)
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an experienced AI instructor. Use simple English."),
    ("human", "Explain {topic} to {audience}. Include one example."),
])

chain = chat_prompt | model
response = chain.invoke({"topic": "Vector Database", "audience": "beginner developers"})
print(response.content)
```

### Pattern B: Dynamic Jinja2 `ChatPromptTemplate` with Loops & Conditionals (Cells 42–44)
```python
from langchain_core.prompts import ChatPromptTemplate

# template_format="jinja2" applies to ALL role messages (uses {{ var }}, {% if %}, {% for %})
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an enterprise AI assistant.\nFollow these rules:\n"
            "{% for rule in rules %}- {{ rule }}\n{% endfor %}",
        ),
        (
            "human",
            "Question:\n{{ question }}\n\n"
            "{% if output_format == 'json' %}Return the response in JSON format."
            "{% else %}Return the response in Markdown.{% endif %}",
        ),
    ],
    template_format="jinja2",
)

result = prompt.invoke({
    "rules": ["Do not fabricate information", "Keep the answer concise", "Use only the supplied context"],
    "question": "What is RAG?",
    "output_format": "json",
})
for msg in result.to_messages():  # Inspect rendered SystemMessage & HumanMessage
    print(msg.type.upper(), ":", msg.content)
```

### Pattern C: Externalized Versioned JSON Registry (`prompt.json`) + `load_prompt()` (Cells 56–67)
```python
import json
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Example entry inside prompt.json:
# "rag_prompt": {
#   "version": "1.0.0",
#   "template_format": "jinja2",
#   "messages": [
#     {"role": "system", "template": "You are a RAG assistant. Answer only from the provided context. If the answer is not available, say 'I do not have enough information.'"},
#     {"role": "human", "template": "Context:\n{{ context }}\n\nQuestion:\n{{ question }}"}
#   ]
# }

def load_prompt(prompt_name: str, registry_path: Path = Path("prompt.json")) -> ChatPromptTemplate:
    with registry_path.open("r", encoding="utf-8") as file:
        prompts = json.load(file)

    if prompt_name not in prompts:
        raise ValueError(f"Prompt '{prompt_name}' not found.")

    config = prompts[prompt_name]
    messages = [(m["role"], m["template"]) for m in config["messages"]]
    return ChatPromptTemplate.from_messages(messages, template_format=config["template_format"])

# Plug loaded JSON prompt directly into an LCEL chain
chain = load_prompt("rag_prompt") | ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
response = chain.invoke({
    "context": "Employees receive 24 paid leaves annually.",
    "question": "How many paid leaves do employees receive?",
})
print(response.content)
```

### Pattern D: Centralized Prompt Management with LangSmith Hub (Cells 71–73)
```python
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate

# Requires LANGSMITH_API_KEY in environment / .env
client = Client()

# 1. Push & version a prompt template to LangSmith Hub
prompt = ChatPromptTemplate.from_template("Explain {topic} in simple English.")
client.push_prompt("ai-teaching-prompt", object=prompt)

# 2. Pull at runtime (in production, pin a specific commit tag/hash: "ai-teaching-prompt:<commit>")
pulled_prompt = client.pull_prompt("ai-teaching-prompt")
result = pulled_prompt.invoke({"topic": "RAG"})
print(result)
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Broken Code Cell 48 in `prompting.ipynb` (Cells 48–52):** Cell 48 is typed as a `[CODE]` cell but contains raw Markdown (`### Architecture of JSON Prompt Management...`) instead of loading `prompts.json` (`prompts = json.load(open("prompts.json"))`). Running top-to-bottom raises a `SyntaxError` in Cell 48 and `NameError: name 'prompts' is not defined` in Cell 49.
- **Input/Variable mismatch bug (`prompting.ipynb` Cells 29–32):** The Jinja2 template checks `{% if user_type == "premium" %}`, but Cell 31 prompts `"Enter difficulty level (easy/medium/hard): "` and passes `difficulty_level` into `"user_type"`, so the `"premium"` branch will never trigger if the user follows the input prompt.
- **Minor table typo (`prompting.ipynb` Cell 18):** The comparison table lists `ChatGoogleGenerativeAI` twice under Target Model.
- **Key naming drift between JSON files:** `prompts.json` names the summary entry `"summary_prompt"`, whereas `prompt.json` names it `"summarization_prompt"`.
- **Relative path & repeated disk reads in `load_prompt()` (Cell 57):** `open("prompt.json")` fails if the script runs from a different working directory and re-reads disk on every invocation—resolve relative to `Path(__file__).parent` and cache the parsed JSON in production.
- **Jinja2 vs. f-string braces & SSTI security:** Default f-string templates require escaping literal JSON braces as `{{` / `}}`, whereas `template_format="jinja2"` uses `{{ var }}` and avoids single-brace JSON clashes. Never construct a Jinja2 *template string* from untrusted user input (Server-Side Template Injection risk)—always pass user text strictly as runtime `.invoke({...})` variables.
- **LangSmith Hub auth & unpinned pulls (Cells 71–73):** `Client()` requires `LANGSMITH_API_KEY` in `.env`/environment. Calling `client.pull_prompt("ai-teaching-prompt")` without pinning a commit hash/tag always fetches the latest revision—pin versions in production so UI edits don't silently break live traffic.
- **RAG refusal grounding:** Always pair *"Answer only from the provided context"* with an explicit fallback string (as in `prompt.json`'s `rag_prompt`: *"If the answer is not available, say 'I do not have enough information.'"*).

---

## 5. Active Recall Self-Check

1. **You are building a customer support classifier that must pick one label from a changing list of company categories. When should you use Zero-Shot vs. Few-Shot prompting, and how does `prompt.json`'s `classification_prompt` inject dynamic categories?**
   <details><summary>Answer</summary>
   Use **Zero-Shot** for obvious, well-defined labels when token budget is tight; switch to **Few-Shot** (`N` diverse examples) when edge cases or strict label formatting cause inconsistent predictions. `prompt.json`'s `classification_prompt` uses `template_format="jinja2"` with `{% for category in categories %}- {{ category }}\n{% endfor %}` so allowed labels are injected dynamically at runtime.
   </details>

2. **Why is `ChatPromptTemplate.from_messages(...)` preferred over `PromptTemplate.from_template(...)` for a production RAG assistant?**
   <details><summary>Answer</summary>
   `PromptTemplate` outputs a single monolithic string with no role distinction, whereas `ChatPromptTemplate` emits structured role messages (`SystemMessage` + `HumanMessage`). Placing grounding/refusal rules in the `system` message and retrieved context + user question in the `human` message aligns with how chat/instruct models prioritize system instructions over user input.
   </details>

3. **Why switch from LangChain's default f-string template format to `template_format="jinja2"`?**
   <details><summary>Answer</summary>
   Standard f-strings only support static `{variable}` substitution (and clash with literal JSON `{}` braces). Setting `template_format="jinja2"` enables runtime conditionals (`{% if %}` / `{% elif %}` for audience level, user tier, or output format) and loops (`{% for rule in rules %}`), plus uses `{{ var }}` so literal single JSON braces don't need escaping.
   </details>

4. **Compare `prompts.json` and `prompt.json` in this module. Why does `prompt.json` + `load_prompt()` scale better, and what two production improvements should you add to `load_prompt()`?**
   <details><summary>Answer</summary>
   `prompts.json` stores flat f-string values with no roles, versions, or Jinja2 support. `prompt.json` stores `version`, `template_format`, and structured `messages` (`role` + `template`) that `load_prompt()` turns directly into a `ChatPromptTemplate`. In production, harden `load_prompt()` by (1) resolving `prompt.json` via an explicit/module-relative `Path` instead of CWD, and (2) caching the loaded JSON instead of re-reading disk on every request.
   </details>

5. **When should a team graduate from local `prompt.json` to LangSmith Hub (`push_prompt` / `pull_prompt`), and what production risk arises if you pull `"ai-teaching-prompt"` without a commit tag?**
   <details><summary>Answer</summary>
   Graduate to **LangSmith Hub** when multiple team members iterate, version, and deploy prompts independently of backend code releases. Pulling an unpinned prompt name always fetches the latest revision at runtime, so an untested edit in the Hub UI can immediately break live production traffic—always pin a commit hash or release tag in production.
   </details>

6. **Spot two concrete bugs directly inside `prompting.ipynb` (Cells 29–32 and Cells 48–52).**
   <details><summary>Answer</summary>
   (1) In Cells 29–32, the Jinja2 template checks `{% if user_type == "premium" %}`, but Cell 31 asks for `"difficulty level (easy/medium/hard)"` and passes it to `"user_type"`, so the `"premium"` branch never runs. (2) Cell 48 is a `[CODE]` cell containing raw Markdown instead of loading `prompts.json`, causing a `SyntaxError` in Cell 48 and `NameError` for `prompts` in Cell 49.
   </details>

---

## 6. Visual / Handwritten Reference Files

- `Notes/Day - 38 Prompting/` was inspected and is currently an **empty directory (`0` files; `0` image-only PDFs skipped)**.
