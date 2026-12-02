# Module 06 — Agentic AI: Pydantic V2 & Data Validation

## 1. Overview & Source Map

**Pydantic V2** is the data-validation and schema-enforcement backbone of modern GenAI and Agentic AI systems. Instead of brittle imperative `if`/`isinstance()` checks, Pydantic uses standard Python type annotations and a Rust-powered validation core (`pydantic-core`) to validate untrusted inputs, coerce compatible types, surface all field errors in a single `ValidationError`, and emit OpenAPI-compatible JSON Schemas. In Agentic AI workflows, Pydantic directly powers **LLM structured outputs** (`llm.with_structured_output(Schema)`), **deterministic routing** (`Literal["RAG", "WEB", "CALCULATOR"]`), **LangChain tool input schemas** (`@tool(args_schema=...)`), **validated LangGraph state** (`StateGraph(AgentState)`), and **`.env` secrets management** (`BaseSettings` + `SecretStr`).

### Primary Sources Read (531 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [04_pydantic.ipynb](../../06_Agentic_AI/03_pydantic_validation/04_pydantic.ipynb) | 114 (25 / 89) | Hands-on Masterclass §§1–12: manual Python checks vs. `BaseModel`, `UserRegistration` (`EmailStr`), `Product`, `MoneyTransfer`, `ModelConfig`, `ChatGroq.with_structured_output` (`PersonDetails`, `RouteDecision`), 4 field nullability rules, V2 serialization/deserialization/copy APIs, `@field_validator` vs. `@model_validator`, and nested schemas (`Address`, `Company`, `User`) |
| 2 | [05_complete_pydantic_0_to_204_all_code.ipynb](../../06_Agentic_AI/03_pydantic_validation/05_complete_pydantic_0_to_204_all_code.ipynb) | 417 (214 / 203) | Complete V2 Reference §§0–204: V1→V2 migration, parsing variants, `Field()` & `Annotated` constraints, built-in & `pydantic-extra-types`, discriminated unions & aliases, 4 validator modes (`before`/`after`/`plain`/`wrap`) & functional validators, serialization & `@computed_field`, `ConfigDict`/strict/`extra`, `RootModel`/generics/partial JSON/`TypeAdapter`/`@validate_call`, `BaseSettings`, FastAPI, and GenAI/LangGraph/Tool schemas |

### Matching `Notes/` Folders Checked
- None (no dedicated `Notes/Day - X` folder maps to this submodule).

---

## 2. Conceptual Deep Dive

### Validation Lifecycle & Agentic AI Architecture

```text
  [A] PYDANTIC V2 VALIDATION & SERIALIZATION PIPELINE
  ───────────────────────────────────────────────────
  Raw Input (dict / JSON / kwargs)
         │
         ▼
  [1. "before" Validators]   ──► Preprocess raw input (e.g., strip whitespace, reshape dict)
         │
         ▼
  [2. Rust Core Parsing]     ──► Type coercion ("30" → 30) + Field() constraints (ge, min_length)
      (or "plain" validator)     (or strict=True to reject coercion)
         │
         ▼
  [3. "after" Field Validators]  ──► Custom single-field checks & normalization (.title())
         │
         ▼
  [4. "after" Model Validators]  ──► Cross-field invariants (password == confirm_password,
         │                           role == ADMIN and age >= 21) — must return self
         ▼
  Validated BaseModel Instance
         │
         ├──► model_dump() / model_dump_json()   (incl. @computed_field, exclude_none, etc.)
         ├──► model_json_schema()                (OpenAPI / LLM tool & structured-output schema)
         └──► model_copy(update={...})           (shallow copy; does NOT re-run validation!)

  [B] PYDANTIC IN AGENTIC AI & LANGGRAPH
  ──────────────────────────────────────
  .env / Env Vars ──► AISettings(BaseSettings + SecretStr + HttpUrl)
                                     │
                                     ▼
  User Query ──► ChatGroq.with_structured_output(RouteDecision)
                                     │
                       Literal["RAG", "WEB", "CALCULATOR"]
                        /              |               \
                       ▼               ▼                ▼
                   [RAG Node]     [WEB Node]   [@tool(args_schema=CalculatorInput)]
                                                        │
                                                        ▼
                                            StateGraph(AgentState)
                                    (Pydantic BaseModel OR TypedDict State)
```

### 1. Pydantic V1 → V2 Migration & Core Lifecycle APIs (`04_pydantic` §§8–10; `05_complete_pydantic` §§1, 9–14)
| V1 (Deprecated) | V2 (Current) | Purpose & Key Notes |
| :--- | :--- | :--- |
| `.dict()` | `.model_dump()` | Export model to a Python `dict` (supports `mode="json"`, `include`, `exclude`, `exclude_none`, `exclude_unset`, `exclude_defaults`) |
| `.json()` | `.model_dump_json()` | Serialize directly to a JSON string in Rust |
| `.parse_obj(data)` | `.model_validate(data)` | Validate & coerce a Python `dict` (or ORM object with `from_attributes=True`) into a model |
| `.parse_raw(raw_json)` | `.model_validate_json(raw_json)` | Parse & validate a raw JSON string directly in Rust (faster than `json.loads` + `model_validate`) |
| — | `.model_validate_strings(data)` | Validate a dictionary where all values are strings (e.g., query params / CSV rows) |
| `.construct(...)` | `.model_construct(...)` | Build a model **skipping all validation** — use ONLY for already-trusted data |
| `.schema()` | `.model_json_schema()` | Generate OpenAPI-compatible JSON Schema (used internally by LLMs & FastAPI) |
| `.copy(update=...)` | `.model_copy(update=...)` | Shallow copy with optional field overrides (**skips re-validation**) |
| `.update_forward_refs()` | `.model_rebuild()` | Resolve forward references / self-referencing recursive models |
| `@validator` | `@field_validator` | Single-field validation/transformation (requires `@classmethod`) |
| `@root_validator` | `@model_validator` | Multi-field / whole-model validation (`mode="before"`, `"after"`, or `"wrap"`) |

### 2. The 4 Field Classification & Nullability Rules (`04_pydantic.ipynb` §7)
| Classification | Type Hint & Default | Must Pass Key? | Accepts `None`? | Example |
| :--- | :--- | :---: | :---: | :--- |
| **Required** | `name: str` | Yes | No | Always mandatory non-null value |
| **Default** | `country: str = "India"` | No | No | Uses `"India"` when omitted |
| **Required but Nullable** | `middle_name: str \| None` | **Yes** | Yes | Key must be passed explicitly, even as `None` |
| **Optional + Nullable** | `nickname: str \| None = None` | No | Yes | Omitting the key defaults to `None` |

### 3. Field Constraints, Built-in Types & Extra Types (`05_complete_pydantic` §§15–58, 180–190)
| Category | Instructor-Covered Constructs | Typical Use Case |
| :--- | :--- | :--- |
| **`Field()` Constraints** | `gt`, `ge`, `lt`, `le`, `multiple_of`, `min_length`, `max_length`, `pattern`, `max_digits`, `decimal_places`, `allow_inf_nan`, `description` | Domain bounds (`price > 0`, `temperature` in `[0, 2]`, `timeout > 0`, `amount > 500`), LLM prompt/schema hints via `description` |
| **Reusable & Dynamic Defaults** | `Annotated[int, Field(ge=18, le=100)]`, `Field(default_factory=list)`, `Field(default_factory=datetime.now)`, `validate_default=True` | Shared domain types (`UserAge`), avoiding shared mutable lists/dicts or frozen class-load timestamps |
| **Built-in Semantic Types** | `EmailStr`, `HttpUrl`, `SecretStr`, `ByteSize`, `Json`, `AwareDatetime`, `PastDate`, `FutureDatetime`, `FilePath`, `DirectoryPath`, `IPvAnyAddress`, `Literal`, `Enum` | API signup emails, masked API keys (`SecretStr`), strict URLs, router enums/literals |
| **`pydantic-extra-types`** | `Color`, `Country`, `Currency`, `PhoneNumber`, `Coordinate`, `MacAddress`, `ISBN`, `TimeZoneName`, `SemanticVersion`, `ULID` | Specialized domain formats (requires installing `pydantic-extra-types`) |

### 4. Custom Validators Matrix (`04_pydantic` §11; `05_complete_pydantic` §§70–87)
| Decorator / Tool | Scope | Modes Supported | Signature & Behavior |
| :--- | :--- | :--- | :--- |
| **`@field_validator("f1", "f2")`** | Single (or listed) field(s) | `after` (default), `before`, `plain`, `wrap` | Uses `@classmethod`: `def fn(cls, value)` (optionally `info: ValidationInfo` for accessing already-validated fields or runtime `context`). Must return the validated/transformed value. |
| **`@model_validator(mode=...)`** | Whole model / cross-field rules | `after`, `before`, `wrap` | `mode="after"` is an instance method `def fn(self) -> Self` (must `return self`); `mode="before"` is `@classmethod def fn(cls, data)` operating on raw input dict. |
| **Functional (`Annotated`)** | Reusable field validators | `AfterValidator`, `BeforeValidator`, `PlainValidator`, `WrapValidator` | Attach validation directly to a reusable type alias (e.g., `TrimmedStr = Annotated[str, BeforeValidator(str.strip)]`). |

- **Understanding the 4 Validator Modes:**
  - **`after` (default):** Runs *after* Pydantic's built-in type coercion and `Field()` checks — safest choice because `value` already has the expected Python type.
  - **`before`:** Runs *before* Pydantic's type parsing — ideal for cleaning raw strings (`.strip()`) or reshaping incoming payloads.
  - **`plain`:** Completely *replaces* Pydantic's built-in validation for that field (no inner coercion runs).
  - **`wrap`:** Receives a `handler: ValidatorFunctionWrapHandler` so you can run logic both before and after calling `handler(value)` (e.g., logging, fallback coercion, error recovery).

### 5. Advanced V2 Capabilities (`05_complete_pydantic` §§59–179)
- **Unions & Discriminated Unions (§§59–61):** Plain `Union[Cat, Dog]` tries each branch until one matches (slower, noisy errors). A **Discriminated Union** (`pet: Union[Cat, Dog] = Field(discriminator="type")` where each branch has a `Literal["cat"]` / `Literal["dog"]` tag) dispatches in $O(1)$ directly to the matching model with clean errors.
- **Aliases & Naming (§§62–69):** `AliasPath("names", 0)` extracts nested JSON paths; `AliasChoices("first_name", "firstName", "fname")` accepts multiple input keys; `to_camel` / `to_pascal` / `to_snake` auto-generate aliases; `populate_by_name=True` lets callers pass either Python field names or aliases.
- **Serialization & Computed Fields (§§88–102):** Control exports with `mode="python"` vs. `mode="json"`, `include`/`exclude`, `exclude_none`, `exclude_unset`, `exclude_defaults`, `@field_serializer`, `@model_serializer`, `SerializeAsAny` (preserve subclass fields), and `@computed_field @property` (derived values included in `model_dump()` and JSON Schema).
- **`ConfigDict`, Strict Mode & `extra` Policies (§§103–116, 165–167):**
  - `extra="ignore"` (default: silently drops unknown keys) vs. `extra="allow"` (stores extras in `obj.model_extra`) vs. `extra="forbid"` (raises `ValidationError` on unknown keys).
  - Key `ConfigDict` flags: `strict=True`, `frozen=True` (immutable/hashable), `validate_assignment=True`, `from_attributes=True` (ORM support), `str_strip_whitespace=True`, `arbitrary_types_allowed=True`, `use_enum_values=True`, `revalidate_instances=...`.
  - Lifecycle hooks & introspection: `model_post_init(self, __context)` runs after initialization; `obj.model_fields_set` tracks which fields were explicitly provided vs. defaulted.
- **Structural, Streaming & Non-`BaseModel` Tools (§§117–159, 170–179):**
  - `RootModel` (wrap top-level lists/primitives), Generic models (`BaseModel, Generic[T]`), `create_model()` (dynamic schemas), `PrivateAttr` / `ClassVar`, Recursive models (+ `model_rebuild()`).
  - **Partial JSON Parsing (§127):** `pydantic_core.from_json(partial_bytes, allow_partial=True)` parses incomplete JSON chunks—useful when streaming structured LLM outputs.
  - **`TypeAdapter` (§§128, 174):** Validates standalone Python types (`list[int]`, `dict[str, User]`, `TypedDict`) without defining a `BaseModel`; instantiate once and reuse for performance.
  - **`@validate_call`** (sync & async function argument validation), `FailFast` (stop on first error), `OnErrorOmit` (skip invalid list items instead of failing the whole list), and **`pydantic_settings.BaseSettings`** (`SettingsConfigDict(env_file=".env", env_prefix=..., env_nested_delimiter="__", secrets_dir="/run/secrets")` + `CliApp.run(Settings)`).

### 6. Trade-off Comparison: Pydantic `BaseModel` vs. `TypedDict` as LangGraph State (`§§198–199`)
| Dimension | Pydantic `BaseModel` State | `TypedDict` State |
| :--- | :--- | :--- |
| **Runtime Validation** | Full runtime type checking, coercion, and `Field()` constraint enforcement on every state update | Static type hints only (no runtime validation on keys/values) |
| **Defaults & Constraints** | Built-in defaults (`attempts: int = Field(default=0, ge=0)`), validators, and computed fields | No built-in defaults or numeric/string constraints |
| **Node Access Syntax** | Attribute access: `state.question`, `state.attempts + 1` | Dictionary key access: `state["question"]`, `state.get("answer")` |
| **Performance Overhead** | Slight validation overhead per node transition | Minimal overhead (native Python `dict`) |
| **When to Choose** | Strict production guardrails, nested schemas, counters/bounds, or untrusted LLM outputs entering state | Lightweight, high-throughput graphs or simple message/key pipelines |

---

## 3. Core Implementation Patterns

### Pattern 1: Domain Validation, Nullability, V2 Lifecycle & Nested Models (`04_pydantic.ipynb` §§2–5, 7–10, 12)
```python
from pydantic import BaseModel, EmailStr, Field, ValidationError


class UserRegistration(BaseModel):
    name: str
    email: EmailStr                      # Requires `email-validator` package
    age: int = Field(ge=18)              # Enforces age >= 18; coerces "25" -> 25
    country: str = "India"               # Default value when omitted
    middle_name: str | None              # Required key, but value may be None
    nickname: str | None = None          # Optional key, defaults to None


class ModelConfig(BaseModel):
    temperature: float = Field(ge=0, le=2)  # Guards LLM sampling bounds
    timeout: int = Field(gt=0)


class Address(BaseModel):
    city: str
    state: str
    pin_code: int


class Company(BaseModel):
    company_name: str
    department: str


class UserProfile(BaseModel):
    name: str
    age: int
    address: Address                     # Automatically validates nested dict
    company: Company


# Single-pass multi-error diagnostics
try:
    UserRegistration(name="Sunny", email="not-an-email", age=15, middle_name=None)
except ValidationError as e:
    print(e)  # Reports BOTH email and age violations together

# V2 Lifecycle: validate dict / JSON -> dump -> shallow copy with update
raw_payload = {
    "name": "Sunny",
    "age": "30",  # Coerced to int(30)
    "address": {"city": "Bengaluru", "state": "KA", "pin_code": 560001},
    "company": {"company_name": "AI Labs", "department": "GenAI"},
}
user = UserProfile.model_validate(raw_payload)
json_str = user.model_dump_json()
user_from_json = UserProfile.model_validate_json(json_str)
schema = UserProfile.model_json_schema()  # OpenAPI / LLM JSON schema

# Immutable-style update (NOTE: model_copy does NOT re-run validators!)
updated_addr = user.address.model_copy(update={"city": "Mumbai"})
```

### Pattern 2: Production Model (`ConfigDict`, Validators, `@computed_field`), Discriminated Unions & Aliases (`04_pydantic` §11; `05_complete_pydantic` §§61, 67, 202)
```python
from datetime import datetime
from enum import Enum
from typing import Annotated, Literal, Union
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    SecretStr,
    computed_field,
    field_validator,
    model_validator,
)


class Role(str, Enum):
    ADMIN = "admin"
    USER = "user"


# Reusable constrained type via Annotated
UserAge = Annotated[int, Field(ge=18, le=100)]


class User(BaseModel):
    model_config = ConfigDict(
        extra="forbid",              # Reject unexpected/hallucinated keys
        validate_assignment=True,    # Re-validate when attributes are mutated
        str_strip_whitespace=True,   # Automatically strip surrounding spaces
    )
    id: int
    name: str = Field(
        min_length=2,
        max_length=50,
        validation_alias=AliasChoices("name", "full_name", "fullName"),
    )
    email: EmailStr
    age: UserAge
    role: Role = Role.USER
    password: SecretStr              # Masked in repr/logs; read via .get_secret_value()
    created_at: datetime = Field(default_factory=datetime.now)  # Evaluated per instance
    tags: list[str] = Field(default_factory=list)               # Avoids mutable default bug

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        return value.title()

    @model_validator(mode="after")
    def validate_admin_age(self):
        # Cross-field rule: runs after all individual fields are validated
        if self.role == Role.ADMIN and self.age < 21:
            raise ValueError("Admin must be at least 21")
        return self                  # MUST return self in mode="after"

    @computed_field
    @property
    def profile_label(self) -> str:
        # Included automatically in model_dump() and model_dump_json()
        return f"{self.name} ({self.role.value})"


# Discriminated Union: O(1) dispatch by Literal tag instead of trying every branch
class Cat(BaseModel):
    type: Literal["cat"]
    meows: bool = True


class Dog(BaseModel):
    type: Literal["dog"]
    barks: bool = True


class PetOwner(BaseModel):
    pet: Union[Cat, Dog] = Field(discriminator="type")
```

### Pattern 3: `TypeAdapter`, Partial JSON Streaming & `BaseSettings` for AI Apps (`05_complete_pydantic` §§127–128, 155, 200)
```python
from pydantic import BaseModel, Field, HttpUrl, SecretStr, TypeAdapter
from pydantic_core import from_json
from pydantic_settings import BaseSettings, SettingsConfigDict

# 1. Partial JSON parsing (useful for streaming incomplete LLM JSON chunks)
partial_json = b'{"name":"Sunny","age":'
partial_result = from_json(partial_json, allow_partial=True)  # -> {'name': 'Sunny'}

# 2. TypeAdapter: validate non-BaseModel types (instantiate ONCE and reuse for speed)
int_list_adapter = TypeAdapter(list[int])
parsed_nums = int_list_adapter.validate_json('["1", "2", "3"]')  # -> [1, 2, 3]


# 3. AI Application Settings loaded from .env + nested env vars (DATABASE__HOST, etc.)
class DatabaseSettings(BaseModel):
    host: str = "localhost"
    port: int = 5432


class AISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",  # Maps DATABASE__HOST -> database.host
    )
    groq_api_key: SecretStr
    model_name: str = "openai/gpt-oss-20b"
    temperature: float = Field(default=0, ge=0, le=2)
    qdrant_url: HttpUrl
    qdrant_api_key: SecretStr
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
```

### Pattern 4: LLM Structured Output (`ChatGroq`), Agentic Routing & Tool `args_schema` (`04_pydantic` §6; `05_complete_pydantic` §§193–196, 203)
```python
from typing import Literal
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)


# 1. Structured Extraction Schema
class PersonDetails(BaseModel):
    name: str = Field(description="Full name of the person")
    age: int = Field(description="Age of the person in years")
    city: str = Field(description="City where the person lives")


structured_llm = llm.with_structured_output(PersonDetails)
person = structured_llm.invoke("Sunny is 30 years old and lives in Bangalore.")


# 2. Deterministic Agentic Routing Schema
class RouteDecision(BaseModel):
    route: Literal["RAG", "WEB", "CALCULATOR"]
    reason: str = Field(description="Reason for selecting route")


# 3. Validated LangChain Tool Input Schema
class CalculatorInput(BaseModel):
    a: float
    b: float
    operation: Literal["add", "subtract", "multiply", "divide"]


@tool(args_schema=CalculatorInput)
def calculator(a: float, b: float, operation: str):
    """Perform basic arithmetic operations."""
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        if b == 0:
            raise ValueError("Division by zero")
        return a / b


router_llm = llm.with_structured_output(RouteDecision)
decision = router_llm.invoke("User question: What is 20 multiplied by 10?")
if decision.route == "CALCULATOR":
    result = calculator.invoke({"a": 20, "b": 10, "operation": "multiply"})
```

### Pattern 5: LangGraph `StateGraph` with Pydantic `BaseModel` vs. `TypedDict` (`05_complete_pydantic` §§197–199)
```python
from typing import Literal
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# Option A: Pydantic BaseModel as LangGraph State (strict validation + defaults + attribute access)
class PydanticAgentState(BaseModel):
    question: str
    answer: str | None = None
    attempts: int = Field(default=0, ge=0)


def process_pydantic(state: PydanticAgentState):
    # Access fields via attributes; return partial dict update
    return {"answer": "Processed", "attempts": state.attempts + 1}


pydantic_builder = StateGraph(PydanticAgentState)
pydantic_builder.add_node("process", process_pydantic)
pydantic_builder.add_edge(START, "process")
pydantic_builder.add_edge("process", END)
pydantic_app = pydantic_builder.compile()


# Option B: TypedDict State + Pydantic Structured Router (lightweight dict access)
class RouteDecision(BaseModel):
    route: Literal["RAG", "WEB", "LLM"]


class DictAgentState(TypedDict):
    question: str
    route: str


def make_supervisor(llm):
    router_llm = llm.with_structured_output(RouteDecision)

    def supervisor(state: DictAgentState):
        decision = router_llm.invoke(state["question"])
        return {"route": decision.route}

    return supervisor


def route_next(state: DictAgentState):
    return state["route"]  # Returns "RAG", "WEB", or "LLM" for add_conditional_edges
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Observed Notebook Bug — `04_pydantic.ipynb` (Cell 98 / 99th cell):** In `Employee.validate_name`, the guard checks `if len(value.strip()) < 3:` but raises `ValueError("Name must contain at least 2 characters")`. A 2-character name (e.g., `"Al"`) fails validation even though the error message claims 2 characters are permitted—always keep condition thresholds and error messages synchronized.
- **Undefined `model` Variable in `05_complete_pydantic_0_to_204_all_code.ipynb` (§§193–197, 203):** Those GenAI/LangGraph cells invoke `model.with_structured_output(...)` directly without defining `model` in the cell. Initialize a LangChain chat model first (e.g., `model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)` as shown in `04_pydantic.ipynb`).
- **`model_copy(update={...})` Silently Skips Validation:** Calling `config.model_copy(update={"temperature": 5.0})` will **not** trigger `Field(ge=0, le=2)` or custom validators. For untrusted updates, either re-validate with `Model.model_validate({**obj.model_dump(), **updates})` or enable `ConfigDict(validate_assignment=True)`.
- **Mutable Default & Timestamp Trap:** Never write `tags: list[str] = []` or `created_at: datetime = datetime.now()` (the timestamp would freeze at import/class-definition time). Always use `Field(default_factory=list)` and `Field(default_factory=datetime.now)`.
- **Required-but-Nullable (`field: str | None`) Trap:** Omitting `= None` makes a nullable field **required**. Calling `User(name="A")` without passing `middle_name=None` raises a `ValidationError` (`Field required`).
- **`extra="ignore"` Silently Drops Misspelled/Hallucinated Keys:** Pydantic's default `extra="ignore"` discards unknown keys without warning. In strict APIs or LLM extraction pipelines where unexpected keys signal prompt drift or client typos, set `ConfigDict(extra="forbid")` (or `extra="allow"` to inspect them via `obj.model_extra`).
- **Performance & `model_construct()` Safety (`§§12, 173–176`):**
  - Prefer `Model.model_validate_json(raw_json)` over `Model.model_validate(json.loads(raw_json))` so parsing and validation happen in one Rust pass without intermediate Python dicts.
  - Instantiate `TypeAdapter(...)` once at module/class scope and reuse it—recreating it inside a loop rebuilds the validator schema on every call.
  - Reserve `Model.model_construct(...)` strictly for already-trusted internal data; it bypasses all validation and coercion.
- **Strict Mode vs. Default Coercion & Optional Dependencies:** By default, Pydantic coerces `"30"` → `30` and `"true"` → `True`; enable `strict=True` (model/field/call level) when exact types are mandatory (e.g., financial amounts). Also install optional packages when using specialized types: `email-validator` (`EmailStr`), `pydantic-settings` (`BaseSettings`), and `pydantic-extra-types`.

---

## 5. Active Recall Self-Check

1. **You define `middle_name: str | None` and `nickname: str | None = None` on a `BaseModel`, then instantiate `User(name="Sunny")` without passing either field. What happens and why?**
   <details><summary>Answer</summary>
   Pydantic raises a `ValidationError` for `middle_name` (`Field required`), while `nickname` silently defaults to `None`. Adding `| None` only allows `None` as a valid value; without `= None`, the key itself is still required (**Required but Nullable** vs. **Optional + Nullable**).
   </details>

2. **When should you choose `@field_validator(..., mode="before")`, `@field_validator(..., mode="after")`, and `@model_validator(mode="after")`? What easy mistake breaks `@model_validator(mode="after")`?**
   <details><summary>Answer</summary>
   - Use `@field_validator(..., mode="before")` to clean or reshape raw input *before* Pydantic parses its type (e.g., stripping whitespace or splitting a comma-separated string).
   - Use `@field_validator(..., mode="after")` (the default) to validate/normalize a single field *after* Pydantic guarantees its Python type (e.g., `.title()`).
   - Use `@model_validator(mode="after")` for cross-field invariants involving multiple attributes (e.g., `self.password != self.confirm_password` or `self.role == Role.ADMIN and self.age < 21`).
   - **Common mistake:** Forgetting to `return self` at the end of a `mode="after"` model validator.
   </details>

3. **Your `ModelConfig` defines `temperature: float = Field(ge=0, le=2)`, yet `cfg.model_copy(update={"temperature": 9.5})` succeeds without raising `ValidationError`. Why did that happen, and how do you safely enforce validation on updates?**
   <details><summary>Answer</summary>
   `model_copy(update={...})` intentionally bypasses validation for speed. To enforce constraints on untrusted updates, either re-validate via `ModelConfig.model_validate({**cfg.model_dump(), "temperature": 9.5})` or enable `model_config = ConfigDict(validate_assignment=True)` and assign the attribute directly (catching `ValidationError`).
   </details>

4. **Why is `pet: Union[Cat, Dog] = Field(discriminator="type")` (with `Literal["cat"]` / `Literal["dog"]`) superior to a plain `pet: Union[Cat, Dog]` in APIs and LLM tool schemas?**
   <details><summary>Answer</summary>
   A plain `Union` tries validating against every branch sequentially, which is slower and produces cluttered multi-branch error messages on failure. A **Discriminated Union** inspects the `Literal` tag (`"type"`) first and dispatches directly in $O(1)$ to the single matching model, yielding faster parsing and pinpointed errors.
   </details>

5. **How do Pydantic `BaseModel` and `TypedDict` differ when passed to `StateGraph(AgentState)` in LangGraph, and how does that change node function code?**
   <details><summary>Answer</summary>
   - **`BaseModel` state** enforces runtime validation, type coercion, defaults, and `Field()` bounds (e.g., `attempts: int = Field(default=0, ge=0)`) on transitions; node functions read values via **attribute access** (`state.attempts + 1`) and still return partial `dict` updates.
   - **`TypedDict` state** provides static typing with zero runtime validation overhead; node functions read values via **dictionary keys** (`state["question"]`). Choose `BaseModel` for strict guardrails/defaults and `TypedDict` for lightweight, high-throughput graphs.
   </details>

6. **Name three Pydantic V2 utilities from the syllabus designed specifically for high-throughput or production GenAI applications (streaming JSON, non-model collections, and secrets).**
   <details><summary>Answer</summary>
   1. **Streaming partial LLM JSON:** `pydantic_core.from_json(partial_bytes, allow_partial=True)` parses incomplete JSON chunks mid-stream.
   2. **Non-`BaseModel` validation & JSON speed:** Reuse a single `TypeAdapter(list[int])` instance (instead of recreating it in loops) and prefer `model_validate_json()` over `json.loads()` + `model_validate()`.
   3. **Secrets & `.env` config:** `pydantic_settings.BaseSettings` with `SettingsConfigDict(env_file=".env", env_nested_delimiter="__")` and `SecretStr` masks API keys like `groq_api_key` and `qdrant_api_key` from accidental logging.
   </details>

---

## 6. Visual / Handwritten Reference Files

- None — no matching `Notes/Day - X` folder or image-only/handwritten PDF exists for `06_Agentic_AI/03_pydantic_validation` (`0` image-only PDFs skipped).
