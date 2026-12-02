# Module 05 — RAG: End-to-End RAG Pipeline

## 1. Overview & Source Map

This module connects every building block of Retrieval-Augmented Generation (**Loading → Chunking → Embedding → Vector Indexing → Retrieval → Grounded Prompting → LLM Generation**) into a single working **LangChain Expression Language (LCEL)** pipeline backed by **Google Generative AI (Gemini)** and **FAISS**. It first establishes why a plain LLM chatbot falls short on private or post-cutoff documents (such as `deepseek-v4-2026.pdf`), then constructs the complete offline indexing and online query pipelines from scratch—including explicit FAISS index initialization and rate-limited batch ingestion.

### Primary Sources Read (50 Cells Total)
| # | Source | Cells / Size | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [RAG_pipeline.ipynb](../../05_RAG/02_RAG_Pipeline/RAG_pipeline.ipynb) | 50 cells (14 MD / 36 Code) | Complete RAG pipeline from scratch: Gemini embeddings & LLM, plain chatbot baseline, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, manual `FAISS` (`IndexFlatL2`), rate-limited batch ingestion, retriever, `PromptTemplate`, and LCEL `rag_chain` |

### Matching `Notes/` Folders Checked
- `Notes/Day - 30 RAG Introduction/` → `Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf` *(11 pages, image-only/handwritten — listed in Section 6)*
- `Notes/Day - 39 MM RAG Project/` *(optional multimodal RAG reference)* → [README.md](../../Notes/Day%20-%2039%20MM%20RAG%20Project/mm-rag-full-stack-genai-bootcamp-1.0/mm-rag-full-stack-genai-bootcamp-1.0-master/README.md) & [src/parsing.py](../../Notes/Day%20-%2039%20MM%20RAG%20Project/mm-rag-full-stack-genai-bootcamp-1.0/mm-rag-full-stack-genai-bootcamp-1.0-master/src/parsing.py) *(modular full-stack MM-RAG scaffold; `ingestion.py`, `retriever.py`, `generation.py`, `config.yaml`, and `prompt.py` are empty placeholder files)*

---

## 2. Conceptual Deep Dive

### End-to-End RAG Architecture (Offline Indexing vs. Online Query)

```text
═══════════════════════════════════════════════════════════════════════════════
 PHASE A: OFFLINE INDEXING PIPELINE (Build Knowledge Base Once / On Update)
═══════════════════════════════════════════════════════════════════════════════
  deepseek-v4-2026.pdf
          │
          ▼  PyPDFLoader(file_path).load()
  list[Document]  (1 Document per page: page_content + {source, page})
          │
          ▼  RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
  chunked_data  (overlapping chunks preserving metadata)
          │
          ▼  Rate-Limited Batch Loop (batch_size=20, 15s pause, 60s on 429)
          │  GoogleGenerativeAIEmbeddings(model='gemini-embedding-2') -> 3072-d
          ▼
  FAISS Vector Store (Local RAM)
  ├── index:                faiss.IndexFlatL2(3072)   [exact L2 vector search]
  ├── docstore:             InMemoryDocstore()        [stores Document objects]
  └── index_to_docstore_id: {}                        [FAISS row ID -> doc UUID]

═══════════════════════════════════════════════════════════════════════════════
 PHASE B: ONLINE QUERY & LCEL GENERATION PIPELINE (Per User Question)
═══════════════════════════════════════════════════════════════════════════════
                         user_query (str)
                                │
            ┌───────────────────┴───────────────────┐  (implicit RunnableParallel)
            ▼                                       ▼
   "context" branch                         "question" branch
   retriever (k=3)                          RunnablePassthrough()
        │ list[Document]                            │
        ▼                                           │
   format_docs() -> "\n\n".join(...)                │
            │ (str)                                 │ (str)
            └───────────────────┬───────────────────┘
                                ▼
             PromptTemplate ({context}, {question})
             "Answer the question based only on the following context..."
                                │ (PromptValue)
                                ▼
             ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite')
                                │ (AIMessage)
                                ▼
             StrOutputParser()  ──►  Final Grounded Answer (str)
```

---

### Stage-by-Stage Walkthrough (`RAG_pipeline.ipynb`)

#### 1. Environment & Model Initialization (Cells 3–15)
- Loads API keys via `dotenv.load_dotenv()` (`GOOGLE_API_KEY`, plus optional `GROQ_API_KEY`).
- **Embedding Model:** `GoogleGenerativeAIEmbeddings(model='gemini-embedding-2')` converts both document chunks (at index time) and user queries (at retrieval time) into **3072-dimensional** dense vectors. Both sides *must* use the exact same embedding model so vectors live in the same semantic space.
- **Chat LLM:** `ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite')` synthesizes the final response; sanity-checked via `llm.invoke('Hi How are you?').content`.

#### 2. Baseline: Plain LLM Chatbot Without RAG (Cells 16–17)
- A simple `while True:` loop calling `llm.invoke(user_input).content` demonstrates the two core motivations for RAG:
  1. **No access to external/post-cutoff/private documents** (e.g., a local research paper like `deepseek-v4-2026.pdf`), forcing the model to refuse or hallucinate.
  2. **Stateless turns** with zero grounding or document provenance.

#### 3. Document Loading & Text Chunking (Cells 18–30)
- **Loading:** Imports interchangeable loaders (`TextLoader`, `DirectoryLoader`, `WebBaseLoader`, `PyPDFLoader`) and loads `deepseek-v4-2026.pdf` with `PyPDFLoader(file_path).load()` → returns `pages` (1 `Document` per page).
- **Chunking:** `RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)` splits pages into bounded chunks via `chunker.split_documents(pages)`.
  - **Why chunk?** LLMs have context limits, and embedding an entire paper into a single vector blurs fine-grained facts (like a release date).
  - **Why `chunk_overlap=200`?** Preserves sentences/facts that sit across chunk boundaries while carrying forward each page's original `metadata` (`source`, `page`).

#### 4. Explicit FAISS Vector Store Anatomy (Cells 31–34)
Instead of hiding internals behind `FAISS.from_documents()`, the notebook wires all four FAISS components explicitly:
1. **`embedding_function=embeddings`** — embeds incoming documents on `add_documents()` and queries on `invoke()`.
2. **`index=faiss.IndexFlatL2(3072)`** — exact brute-force **L2 (Euclidean) distance** index. The dimension (`3072`) must match `gemini-embedding-2`'s output vector size exactly.
3. **`docstore=InMemoryDocstore()`** — FAISS only stores numeric vectors and integer row IDs; `InMemoryDocstore` holds the actual `Document(page_content, metadata)` objects in RAM.
4. **`index_to_docstore_id={}`** — dictionary mapping each FAISS integer index position to its corresponding UUID key inside `docstore`.

#### 5. Rate-Limited Batch Ingestion (Cells 35–36)
- Bulk-embedding a full PDF in one call often triggers API rate limits (`429` / `RESOURCE_EXHAUSTED`).
- The notebook slices `chunked_data` into batches of `batch_size = 20`, calls `vector_store.add_documents(batch)`, sleeps `15` seconds between successful batches, and on `429` / `RESOURCE_EXHAUSTED` pauses `60` seconds and retries the same batch—while immediately re-raising any unrelated exception.

#### 6. Retriever, Grounded Prompt & LCEL Chain (Cells 37–50)
- **Retriever:** `vector_store.as_retriever(search_kwargs={"k": 3})` adapts the FAISS store to LangChain's standard `Runnable` interface (`.invoke(query)` → top-3 `Document`s).
- **Grounded Prompt:** `PromptTemplate.from_template(...)` injects `{context}` and `{question}` with the strict grounding directive: `"Answer the question based only on the following context:"`.
- **Context Formatter:** `format_docs(docs)` joins `[doc.page_content for doc in docs]` with `"\n\n"` into a single plain string.
- **LCEL Pipeline (`|`):**
  ```python
  rag_chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
  ```
  - A Python `dict` at the head of an LCEL chain is automatically converted into a **`RunnableParallel`**, fanning the single input string out to both keys concurrently:
    - `"context"`: `query (str) → retriever → list[Document] → format_docs → str`
    - `"question"`: `query (str) → RunnablePassthrough() → query (str)`
  - The resulting `{"context": str, "question": str}` feeds `prompt` (`PromptValue`) → `llm` (`AIMessage`) → `StrOutputParser()` (clean `str`).

---

### Scaling to a Modular Project (`Notes/Day - 39 MM RAG Project/`)

While `RAG_pipeline.ipynb` keeps all stages in one linear notebook for rapid learning, the optional Day 39 MM-RAG reference repository (`mm-rag-full-stack-genai-bootcamp-1.0-master`) shows how the same 7-step workflow is organized for production engineering (using `uv` + Python 3.12):

```text
mm-rag-full-stack-genai-bootcamp-1.0-master/
├── config/config.yaml              # Centralized model/chunk/path config (scaffold)
├── prompt_library/prompt.py        # Externalized prompt templates (scaffold)
├── src/
│   ├── parsing.py                  # Implemented: class-based ComplexPDFParser
│   ├── ingestion.py                # Chunking + embedding + vector DB load (scaffold)
│   ├── retriever.py                # Retrieval logic (scaffold)
│   └── generation.py               # LLM chain / response generation (scaffold)
├── logger/custom_logger.py         # Structured logging (CustomLogger)
└── exception/custom_exception.py   # Unified error wrapping (DocumentPortalException)
```

- **What's already implemented in Day 39:** `src/parsing.py` refactors the manual `fitz` + `pdfplumber` + `pytesseract` pipeline from `01_Data_Parsing` into a reusable `ComplexPDFParser` class with structured logging (`CustomLogger`) and custom exception wrapping (`DocumentPortalException`). The remaining pipeline modules (`ingestion.py`, `retriever.py`, `generation.py`, `config.yaml`, `prompt.py`) are empty scaffold placeholders awaiting implementation.

---

### Comparison & Trade-Off Tables

#### 1. Plain LLM Chatbot vs. Baseline Notebook RAG vs. Modular MM-RAG Architecture
| Dimension | Plain LLM Chatbot (NB Cells 16–17) | Baseline RAG Pipeline (NB Cells 18–50) | Modular MM-RAG Scaffold (Day 39) |
| :--- | :--- | :--- | :--- |
| **Knowledge Source** | Pre-trained LLM weights only | External PDF (`deepseek-v4-2026.pdf`) via FAISS | Multimodal PDFs (text, OCR, tables, images) |
| **Grounding / Hallucination Risk** | High on private or post-cutoff facts | Low — constrained by retrieved top-`k` context | Low — structured typed `Document`s + logging |
| **Architecture** | Single `while True:` `llm.invoke()` loop | Linear LCEL chain in one Jupyter notebook | Separated `src/`, `config/`, `prompt_library/`, `logger/`, `exception/` |
| **Storage & Persistence** | None | `FAISS` + `InMemoryDocstore` (RAM-only) | Disk artifacts (`parsed_pdf_output/`) + planned persistent vector store |
| **Best Use Case** | General chat / brainstorming | Rapid RAG prototyping & learning LCEL | Production full-stack RAG services |

#### 2. Manual `FAISS(...)` + Batched `add_documents()` vs. One-Shot Ingestion
| Approach | Mechanism | Strengths | Trade-Offs |
| :--- | :--- | :--- | :--- |
| **Explicit `FAISS(...)` + Batched Loop (NB Cells 33–36)** | Create `faiss.IndexFlatL2(dim)` + `InMemoryDocstore()` manually, then `add_documents(batch)` in chunks of 20 with `sleep`/retry | Full control over index metric/dimension; survives `429 RESOURCE_EXHAUSTED` without losing earlier batches | More boilerplate; must match exact embedding dimension (`3072`) |
| **One-Shot `FAISS.from_documents()`** | Embeds & indexes all chunks in a single call | Concise 1-liner for small datasets | Fails entirely if a single rate-limit `429` occurs mid-ingestion |

---

## 3. Core Implementation Patterns

### Pattern A: Environment Setup, Gemini Embeddings & LLM (Cells 4–15)
```python
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

# Guard against None before assigning to os.environ (avoids TypeError if key is missing)
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env")
os.environ["GOOGLE_API_KEY"] = google_api_key

# Embedding model produces 3072-dimensional vectors
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
test_vec = embeddings.embed_query("Hello")  # Use sync embed_query(); aembed_query() requires await

# Chat LLM for final grounded generation
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
print(llm.invoke("Hi, how are you?").content)
```

### Pattern B: Document Loading & Chunking (Cells 19–27)
```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = r"05_RAG/02_RAG_Pipeline/deepseek-v4-2026.pdf"

# Load PDF -> list[Document] (1 Document per page with {source, page} metadata)
pages = PyPDFLoader(file_path).load()

# chunk_overlap=200 keeps sentences/facts intact across chunk boundaries
chunker = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
chunked_data = chunker.split_documents(pages)

print(f"Pages: {len(pages)} -> Chunks: {len(chunked_data)}")
print("Sample metadata:", chunked_data[0].metadata)
```

### Pattern C: Explicit FAISS Vector Store & Rate-Limited Batch Ingestion (Cells 32–36)
```python
import time
import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

# Dimension MUST match embedding model (3072 for gemini-embedding-2; compute dynamically to avoid mismatch)
embedding_dim = len(embeddings.embed_query("dimension check"))
index = faiss.IndexFlatL2(embedding_dim)  # Exact Euclidean (L2) similarity search

vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),  # Stores Document(page_content, metadata) in RAM
    index_to_docstore_id={},      # Maps FAISS integer row IDs -> docstore UUIDs
)

# Add documents in small batches to respect API TPM/RPM quotas
batch_size = 20
max_retries = 5  # Production safeguard over the notebook's unbounded while-loop

for i in range(0, len(chunked_data), batch_size):
    batch = chunked_data[i : i + batch_size]
    retries = 0
    while True:
        try:
            vector_store.add_documents(batch)
            if i + batch_size < len(chunked_data):
                time.sleep(15)  # Proactive pacing between successful batches
            break
        except Exception as e:
            if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) and retries < max_retries:
                retries += 1
                time.sleep(60)  # Back off on rate limit, then retry same batch
            else:
                raise
```

### Pattern D: Retriever, Grounded Prompt & LCEL `rag_chain` (Cells 38–50)
```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Adapt FAISS vector store into a LangChain Runnable retriever (top-3 chunks)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 2. Grounding prompt restricting the LLM to retrieved context
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = PromptTemplate.from_template(template)

# 3. Collapse list[Document] into a single context string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 4. LCEL chain: dict auto-wraps into RunnableParallel so both branches receive the raw query
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("what is a release date of DeepSeek-V4 research paper?")
print(answer)
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Unawaited coroutine bug (NB Cell 11):** `embeddings.aembed_query("Hello")` is an `async` method. Calling it without `await` returns a `<coroutine object ...>` instead of an embedding vector (and triggers a `RuntimeWarning`). Use `embeddings.embed_query("Hello")` in synchronous code.
- **`None` environment variable crash (NB Cells 6–7):** `os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")` raises `TypeError: str expected, not NoneType` if `GROQ_API_KEY` is not set in `.env`—even though Groq isn't used in the rest of the notebook. Always check `if val:` before assigning to `os.environ`.
- **Hardcoded FAISS dimension `3072` (NB Cell 33):** `faiss.IndexFlatL2(3072)` works specifically for `gemini-embedding-2`, but throws a FAISS `AssertionError` if you switch to a 768-dim or 1536-dim model. Compute `len(embeddings.embed_query("test"))` dynamically.
- **In-memory volatility of `FAISS` + `InMemoryDocstore`:** Everything indexed in Cells 33–36 lives strictly in RAM and is lost on kernel restart. Persist to disk with `vector_store.save_local("faiss_index")` (and reload with `FAISS.load_local(...)`) or migrate to a persistent vector DB (`Chroma`, `Qdrant`, `Pinecone`).
- **Unbounded retry loop on `429` (NB Cell 36):** The notebook's `while not success:` retries indefinitely on `429` / `RESOURCE_EXHAUSTED`. If daily quota is exhausted (not just per-minute RPM), the script hangs forever—always add a `max_retries` cap and exponential backoff.
- **Large `chunk_size=3000` × `k=3` context trade-off:** Retrieving 3 chunks of up to 3,000 chars injects up to ~9,000 chars per query. This preserves long multi-paragraph explanations, but can dilute semantic similarity for pinpointed factual questions (e.g., a single release date).
- **Missing refusal instruction & lost page citations:**
  - The prompt says *"Answer the question based only on the following context"*, but does not tell the LLM what to output if the context lacks the answer (e.g., *"If the context does not contain the answer, say 'I don't know based on the provided document.'"*).
  - `format_docs()` joins only `doc.page_content` and drops `doc.metadata` (`page`, `source`), so the LLM cannot cite page numbers unless you format metadata into each chunk (e.g., `f"[Page {doc.metadata.get('page')}]\n{doc.page_content}"`).
- **Stateless execution:** Neither the plain chatbot loop (Cell 17) nor `rag_chain` (Cell 48) tracks conversation history—follow-up questions like *"When was it released?"* lose the antecedent unless chat memory/history rewriting is added.

---

## 5. Active Recall Self-Check

1. **You swap `GoogleGenerativeAIEmbeddings(model='gemini-embedding-2')` for a 768-dimensional embedding model, keep `index = faiss.IndexFlatL2(3072)`, and run `vector_store.add_documents(batch)`. What happens and how do you prevent this permanently?**
   <details><summary>Answer</summary>
   FAISS raises an `AssertionError` (dimension mismatch) because the index expects 3072-float vectors while the model outputs 768-float vectors. Prevent it by computing the dimension dynamically via `dim = len(embeddings.embed_query("test"))` and passing `faiss.IndexFlatL2(dim)`.
   </details>

2. **Why does the low-level `FAISS(...)` constructor require both `docstore=InMemoryDocstore()` and `index_to_docstore_id={}` in addition to `index=faiss.IndexFlatL2(3072)`?**
   <details><summary>Answer</summary>
   FAISS itself is a pure numeric vector index—it only stores float vectors and integer row positions, not text or metadata. `InMemoryDocstore()` holds the actual LangChain `Document(page_content, metadata)` objects in RAM, and `index_to_docstore_id` maps each FAISS integer row ID returned by nearest-neighbor search back to its UUID key in the docstore.
   </details>

3. **During bulk ingestion of 200 PDF chunks, Google's embedding API returns `429 RESOURCE_EXHAUSTED` on batch 4. How does Notebook Cell 36 handle this, and what production safeguard is still missing?**
   <details><summary>Answer</summary>
   Cell 36 ingests in batches of `20` (with a `15s` pause between batches), catches exceptions containing `'429'` or `'RESOURCE_EXHAUSTED'`, sleeps `60s`, and retries the failed batch while re-raising other errors. It is still missing a `max_retries` cap (and exponential backoff), so a hard daily quota exhaustion would loop forever.
   </details>

4. **Trace the exact data types passing through each `|` operator when you call `rag_chain.invoke("What is the release date?")` on `{"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()`.**
   <details><summary>Answer</summary>
   The input `str` enters the leading dict (auto-coerced to `RunnableParallel`). The `"context"` branch runs `str → retriever → list[Document] → format_docs → str`; the `"question"` branch runs `str → RunnablePassthrough() → str`. The merged `dict[str, str]` enters `prompt → PromptValue → llm → AIMessage → StrOutputParser() → str`.
   </details>

5. **Two quick debugging catches from `RAG_pipeline.ipynb`: (a) Why does `embeddings.aembed_query("Hello")` in Cell 11 fail to return a vector list? (b) Why can't the LLM cite exact PDF page numbers in its answer?**
   <details><summary>Answer</summary>
   (a) `aembed_query` is asynchronous and returns an unawaited coroutine object when called without `await`; synchronous code must call `embeddings.embed_query("Hello")`. (b) `format_docs(docs)` only concatenates `doc.page_content` and discards `doc.metadata` (which holds `page` and `source`), so page numbers never reach the prompt.
   </details>

6. **How does the optional Day 39 MM-RAG project (`Notes/Day - 39 MM RAG Project/`) improve upon keeping the entire pipeline in a single notebook like `RAG_pipeline.ipynb`?**
   <details><summary>Answer</summary>
   It decomposes the monolith into maintainable, testable components—`config/config.yaml` (centralized parameters), `prompt_library/prompt.py` (versioned prompts), `src/` (`parsing.py`, `ingestion.py`, `retriever.py`, `generation.py`), structured logging (`CustomLogger`), and unified exception handling (`DocumentPortalException`)—and upgrades parsing to a class-based `ComplexPDFParser` for multimodal PDFs.
   </details>

---

## 6. Visual / Handwritten Reference Files

The PDF in `Notes/Day - 30 RAG Introduction/` was inspected with PyMuPDF (`fitz`) and confirmed to be a **100% image-only handwritten scan (0 extractable text characters)**, so its contents were not guessed. Review it visually alongside these notes:

- [Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf](../../Notes/Day%20-%2030%20RAG%20Introduction/Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf) — `Notes/Day - 30 RAG Introduction/Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf` *(11 pages, 11 images, 0 text chars)*
