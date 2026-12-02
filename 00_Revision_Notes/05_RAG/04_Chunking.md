# Module 05 — RAG: Chunking

## 1. Overview & Source Map

**Chunking** divides large or complex data into smaller, meaningful units so each unit can be embedded, indexed, and retrieved independently before entering the LLM's context window. It sits immediately between **Data Parsing** and **Embeddings / Vector DB** (`Parsed Docs → Chunking → Embeddings → Vector DB → Retriever → LLM`), directly governing the trade-off between retrieval precision, surrounding context, and token cost. Crucially, chunking is a **design choice, not a compulsory step**—short inputs, atomic records (FAQs, tickets), and exact SQL tables should often skip chunking altogether.

### Primary Sources Read (140 Notebook Cells + 1 Companion DOCX)
| # | Source | Size / Cells | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [Chunking_Methods.ipynb](../../05_RAG/04_Chunking/Chunking_Methods.ipynb) | 79 cells (27 MD / 52 Code) | Fixed-size, `CharacterTextSplitter`, `RecursiveCharacterTextSplitter`, `TokenTextSplitter`, custom content-aware, `MarkdownHeaderTextSplitter` + two-stage recursive, **Semantic Chunking from scratch** (sentence windows + `all-MiniLM-L6-v2` + percentile sweep), `chunk_stats()` comparison & retrieval evaluation |
| 2 | [Chunking_Masterclass_Practical.ipynb](../../05_RAG/04_Chunking/Chunking_Masterclass_Practical.ipynb) | 61 cells (34 MD / 27 Code) | API-key-free masterclass: why chunk, `should_chunk()`, all 8 LangChain splitters (adding `HTMLHeaderTextSplitter`, `RecursiveJsonSplitter`, `PythonCodeTextSplitter`, `NLTKTextSplitter`), size/overlap grid, **Parent-Child**, **Image Tiling**, **Table Chunking & serialization vs. SQL**, 10 common mistakes |
| 3 | [Chunking_Complete_Classroom_Practical.docx](../../05_RAG/04_Chunking/Chunking_Complete_Classroom_Practical.docx) | 240 paragraphs, 2 tables | Printable classroom companion mirroring `Chunking_Masterclass_Practical.ipynb` (deduplicated) |

### Matching `Notes/` Folder Checked
- `Notes/Day - 36 Chunking/` → `Class-35-Chuking-Handwritten-notes.pdf` *(15 pages, image-only/handwritten — listed in Section 6)*

---

## 2. Conceptual Deep Dive

### Chunking Decision & Multi-Modal Routing Flow

```text
                            PARSED DATA INPUT
                                    │
                      ┌─────────────▼─────────────┐
                      │   Is Chunking Required?   │
                      └──────┬──────────────┬─────┘
                             │ NO           │ YES (large / multi-topic / semantic RAG)
                             ▼              │
            • Short input (< context limit) │
            • Atomic record (FAQ / ticket)  │
            • Exact SQL aggregation/filter  │
              ──► Query directly / SQL      │
                                            ▼
          ┌─────────────────────────────────┴─────────────────────────────────┐
          │                          ROUTE BY MODALITY                        │
          ▼                                 ▼                                 ▼
   TEXT & STRUCTURED DOCS             HIGH-RES IMAGES                  STRUCTURED TABLES
   ──────────────────────             ───────────────                  ─────────────────
   • Baseline: RecursiveCharacter     • Store BOTH:                    • Row-based (+ overlap)
   • Strict tokens: TokenTextSplitter   1. Full image (global)         • Category-based (groupby)
   • MD/HTML: Header + 2-Stage Rec.     2. Overlapping grid tiles      • Column-based (keep join
   • JSON: RecursiveJsonSplitter           + bounding_box (local)        key like Order_ID!)
   • Code: PythonCodeTextSplitter                                      • Serialize w/ headers
   • Sentences: NLTKTextSplitter                                         ("Column: Value")
   • Long policy: Parent-Child                                         • Exact totals/joins?
   • Topic shifts: Semantic / Agentic                                    ──► Use SQL, not RAG
```

---

### 2.1 Foundations: Why Chunk, When NOT to Chunk & Overlap Math

- **5 Reasons We Chunk:** (1) Respect LLM & embedding **context-window limits**, (2) improve **retrieval accuracy** (focused single-topic vectors beat diluted full-document vectors), (3) **lower token usage & API cost**, (4) **faster** embedding/indexing/retrieval, and (5) send **only relevant context** to the LLM.
- **The Core Balance:**
  - **Too small** → loses surrounding explanation / breaks meaning.
  - **Too large** → mixes unrelated topics, hurting retrieval precision.
  - **Excessive overlap** → inflates storage, duplicate text, and token cost.
- **Sliding-Window Step Formula:** Given `chunk_size` and `overlap` (`0 <= overlap < chunk_size`), consecutive chunks advance by `step = chunk_size - overlap`. Example: `chunk_size=10, overlap=2` → `step=8`, starting at indices `0, 8, 16, 24`.
- **When NOT to Chunk (`should_chunk()` logic):** Skip chunking when (a) exact SQL queries can retrieve/aggregate rows, (b) records are already complete logical units fitting within the context window (FAQs, support tickets, product descriptions), or (c) the entire short document is needed to answer the question.

---

### 2.2 Core Text & Structure-Aware Splitters (`langchain_text_splitters`)

| Splitter / Method | Splitting Mechanism | Key Parameters | Best For / Caveat |
| :--- | :--- | :--- | :--- |
| **Manual Fixed-Size** | Pure character slicing with `step = chunk_size - overlap` | `chunk_size`, `overlap` | Teaching baseline; breaks words, sentences, and headings mid-way |
| **`CharacterTextSplitter`** | Splits on **one** separator (`"\n\n"`), measured by `len` | `separator="\n\n"`, `chunk_size`, `chunk_overlap` | Simple predictable docs; **separator-driven** (an oversized block without the separator can exceed `chunk_size`) |
| **`RecursiveCharacterTextSplitter`** | Tries ordered separators recursively: `Paragraph → line → sentence → word → char` | `separators=["\n\n", "\n", ". ", " ", ""]`, `add_start_index=True` | **Default starting baseline** for PDFs, reports, articles, policies |
| **`TokenTextSplitter`** | Splits directly by tokenizer tokens (character count ≠ token count!) | `encoding_name="cl100k_base"`, `chunk_size`, `chunk_overlap` | Strict model/embedding token limits (varies with code, numbers, language) |
| **`NLTKTextSplitter`** | Sentence-boundary splitting via NLTK tokenizer | `chunk_size`, `chunk_overlap` (needs `punkt` + `punkt_tab`) | Natural-language prose where sentence integrity is critical |
| **Custom Content-Aware** | Paragraph-first split; falls back to regex sentence split `(?<=[.!?])\s+` for oversized paragraphs | `max_characters=300` | Educational demonstration of boundary-aware vs. blind fixed-size splitting |
| **`MarkdownHeaderTextSplitter`** | Splits on `#` / `##` / `###` and stores heading hierarchy in `metadata` | `headers_to_split_on`, `strip_headers=True` | Structured Markdown docs; pair with **Two-Stage Recursive** for long sections |
| **`HTMLHeaderTextSplitter`** | Splits on `<h1>`, `<h2>`, `<h3>` tags preserving heading metadata | `headers_to_split_on=[("h1", "Header 1"), ...]` | HTML pages/docs (or `HTMLSemanticPreservingSplitter` for rich HTML) |
| **`RecursiveJsonSplitter`** | Splits nested JSON objects while preserving key hierarchy | `max_chunk_size=220`, `convert_lists=True` | Structured JSON payloads / API exports |
| **`PythonCodeTextSplitter`** | Splits Python source at class/function syntax boundaries | `chunk_size=180`, `chunk_overlap=20` | Source code RAG (never slices mid-function when avoidable) |

- **Two-Stage Production Pattern (`Chunking_Methods.ipynb` Cells 59–60):** A heading-based section from `MarkdownHeaderTextSplitter` may still exceed your chunk size limit. Always chain:
  `Stage 1: MarkdownHeaderTextSplitter (preserves header metadata)` → `Stage 2: RecursiveCharacterTextSplitter.split_documents(header_docs)` (caps chunk size while inheriting heading metadata!).

---

### 2.3 Advanced Strategies: Parent-Child, Semantic & Agentic Chunking

#### 1. Parent-Child Chunking (`Chunking_Masterclass_Practical.ipynb` Section 8)
Resolves the precision-vs-context dilemma by maintaining **two linked levels**:
- **Child chunks** (small & precise, e.g., `chunk_size=140, overlap=20`) → embedded & searched for high-precision matching.
- **Parent chunks** (larger & richer, e.g., `chunk_size=420, overlap=40`) → linked via `metadata["parent_id"]` and returned to the LLM so it sees the full policy section (e.g., *Eligibility + Required documents + Approval process*).

#### 2. Semantic Chunking from Scratch (`Chunking_Methods.ipynb` Section 9)
Creates boundaries dynamically where **meaning/topic shifts**, so chunks have variable lengths:
1. **Sentence splitting:** Break text into sentences via `split_sentences()`.
2. **Sliding sentence windows (`buffer_size=1`):** Combine neighbors (`S1+S2`, `S1+S2+S3`, `S2+S3+S4`, ...) so each embedding captures local context rather than an isolated short sentence.
3. **Normalized local embeddings:** Encode windows with `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", normalize_embeddings=True)` (with an offline **TF-IDF fallback** for demo runnability—explicitly lexical, *not* true semantic).
4. **Cosine distance spikes:** Since vectors are L2-normalized, adjacent similarity is `np.sum(emb[:-1] * emb[1:], axis=1)` and semantic distance is `1 - similarity`.
5. **Percentile breakpoint threshold:** `threshold = np.percentile(distances, breakpoint_percentile)` (default `75`). Split wherever `distance > threshold`.
   - **Sensitivity law (tested across `[50, 65, 75, 85, 90]`):** **Lower percentile → more breakpoints → more/smaller chunks**; **higher percentile → fewer breakpoints → fewer/larger chunks**.

#### 3. Agentic / LLM-Based Chunking
An LLM inspects the text and chooses logical boundaries for irregular documents. Because it is **more expensive, slower, and less deterministic**, always benchmark it against a strong `RecursiveCharacterTextSplitter` baseline before adopting it in production.

---

### 2.4 Non-Text Chunking: Images & Tables (`Chunking_Masterclass_Practical.ipynb` Sections 11–13)

- **Image Chunking (Overlapping Grid Tiling):**
  - Divides high-resolution scans, maps, diagrams, or satellite images into overlapping tiles (`rows=2, columns=3, overlap=30`) recording each tile's `bounding_box = (x1, y1, x2, y2)` so small text/objects aren't lost during resizing.
  - **Dual-Representation Rule:** Store **both** the **Full Image** (*global relationships/context*) and **Image Tiles** (*local detail*).
- **Table Chunking & Serialization:**
  - **Row-based with overlap:** `chunk_table_by_rows(table, chunk_size=3, overlap=1)` preserves row continuity.
  - **Category-based:** `sales_table.groupby("Category")` groups rows by business meaning (more semantic than arbitrary row windows).
  - **Column-based (wide tables):** Split columns into logical groups (`product_information`, `sales_metrics`, `location_information`), **always duplicating a shared join key (`Order_ID`) in every group**.
  - **Embedding-friendly serialization (`serialize_table_chunk`):** Always include `Table: <name>` and explicit `Column: Value` labels per row (never raw unlabeled values), preserving units and metadata.
  - **When NOT to embed a table:** If data lives in SQL and users ask exact totals, filters, averages, or joins → use **SQL generation** (`Question → SQL → Exact rows/aggregation → LLM explanation`), not vector retrieval.

---

### Master Strategy-Selection Matrix

| Data / Requirement | Suggested Starting Strategy | Key Advantage | Watch-Out |
| :--- | :--- | :--- | :--- |
| General text, PDFs, reports | `RecursiveCharacterTextSplitter` | Natural boundaries + bounded size | Tune `chunk_size`/`overlap` via real queries |
| Strict model/embedding token cap | `TokenTextSplitter` (`cl100k_base`) | Exact token budget compliance | Match tokenizer to target model |
| Structured Markdown docs | `MarkdownHeaderTextSplitter` + Recursive | Keeps heading hierarchy in metadata | Oversized sections need Stage-2 recursive split |
| Web / HTML docs | `HTMLHeaderTextSplitter` / `HTMLSemanticPreservingSplitter` | Preserves `h1`–`h3` section hierarchy | Strip boilerplate nav/footer tags first |
| Nested JSON payloads | `RecursiveJsonSplitter` (`convert_lists=True`) | Keeps JSON structure valid & intact | Large flat arrays need `convert_lists=True` |
| Source code repositories | `PythonCodeTextSplitter` (language-aware) | Avoids splitting mid-function/class | Language-specific separators matter |
| Long policy / compliance manuals | **Parent-Child Chunking** | Precise child retrieval + rich parent context | Requires parent-ID lookup at retrieval time |
| Topic-heavy / unstructured prose | **Semantic Chunking** (sentence windows) | Splits on actual topic shifts | Extra embedding cost + percentile tuning |
| Highly irregular documents | **Agentic / LLM-based Chunking** | Adapts to messy layouts | Slow, costly, non-deterministic |
| High-res diagrams / scans | **Image Tiling** (full image + overlapping tiles) | Preserves tiny text & objects | Keep full image for global context |
| PDF tables vs. SQL tables | **Row/Category/Column + Labeled Serialization** (PDF) / **SQL** (DB) | Preserves headers, units & join keys | Never use vector RAG for exact SQL sums/joins |

---

## 3. Core Implementation Patterns

### Pattern A: Core LangChain Splitters & Two-Stage Markdown Pattern (NB 1 & NB 2)
```python
import nltk
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter,
    RecursiveJsonSplitter,
    PythonCodeTextSplitter,
    NLTKTextSplitter,
)

# 1. Default general-purpose baseline (add_start_index tracks char offset in metadata)
recursive_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],
    chunk_size=300,
    chunk_overlap=50,
    length_function=len,
    add_start_index=True,
)
docs = recursive_splitter.create_documents([text], metadatas=[{"source": "sample.txt"}])

# 2. Exact token-budget splitting (character count != token count)
token_chunks = TokenTextSplitter(
    encoding_name="cl100k_base", chunk_size=80, chunk_overlap=15
).split_text(text)

# 3. Two-Stage Production Pattern: Structure first -> Recursive cap second
md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")],
    strip_headers=True,
)
header_docs = md_splitter.split_text(markdown_text)
bounded_docs = RecursiveCharacterTextSplitter(
    chunk_size=250, chunk_overlap=40, separators=["\n\n", "\n", ". ", " ", ""]
).split_documents(header_docs)  # Preserves Header 1/2/3 metadata on every sub-chunk

# 4. Structured HTML, JSON, Python Code, and NLTK Sentence splitters
html_chunks = HTMLHeaderTextSplitter([("h1", "Header 1"), ("h2", "Header 2")]).split_text(html_text)
json_chunks = RecursiveJsonSplitter(max_chunk_size=220).split_json(json_data=data, convert_lists=True)
code_chunks = PythonCodeTextSplitter(chunk_size=180, chunk_overlap=20).split_text(python_code)

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)  # Required on newer NLTK releases
sent_chunks = NLTKTextSplitter(chunk_size=220, chunk_overlap=20).split_text(text)
```

### Pattern B: Parent-Child Chunking Construction (`Chunking_Masterclass_Practical.ipynb` Cell 39)
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=420, chunk_overlap=40)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=140, chunk_overlap=20)

parent_docs = parent_splitter.create_documents([sample_text], metadatas=[{"source": "policy.txt"}])
parent_child_records = []

for p_idx, parent in enumerate(parent_docs, start=1):
    # Tag every child chunk with its parent_id so retrieval can fetch the full parent context
    children = child_splitter.create_documents(
        [parent.page_content],
        metadatas=[{"source": "policy.txt", "parent_id": f"parent-{p_idx}"}],
    )
    for c_idx, child in enumerate(children, start=1):
        parent_child_records.append({
            "parent_id": f"parent-{p_idx}",
            "child_id": f"parent-{p_idx}-child-{c_idx}",
            "child_text": child.page_content,
            "parent_text": parent.page_content,
        })
```

### Pattern C: Semantic Chunking from Scratch (`Chunking_Methods.ipynb` Cells 49, 63–65)
```python
import re
import numpy as np

def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

def create_sentence_windows(sentences: list[str], buffer_size: int = 1) -> list[str]:
    # Include +-buffer_size neighboring sentences so each vector captures local context
    return [
        " ".join(sentences[max(0, i - buffer_size) : min(len(sentences), i + buffer_size + 1)])
        for i in range(len(sentences))
    ]

def semantic_chunking(text: str, breakpoint_percentile: float = 75, buffer_size: int = 1) -> list[str]:
    sentences = split_sentences(re.sub(r"\n+", " ", text))  # Single \n+ fixes notebook's double-escaped bug
    if len(sentences) <= 1:
        return sentences

    windows = create_sentence_windows(sentences, buffer_size=buffer_size)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb = np.asarray(model.encode(windows, normalize_embeddings=True, show_progress_bar=False))

    # Dot product of L2-normalized vectors == cosine similarity; distance = 1 - similarity
    distances = 1.0 - np.sum(emb[:-1] * emb[1:], axis=1)
    threshold = float(np.percentile(distances, breakpoint_percentile))  # Lower percentile -> more chunks
    breaks = {i for i, d in enumerate(distances) if d > threshold}

    chunks, current = [], []
    for i, sent in enumerate(sentences):
        current.append(sent)
        if i in breaks:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks
```

### Pattern D: Overlapping Image Tiling (`Chunking_Masterclass_Practical.ipynb` Cell 47)
```python
import math
from pathlib import Path
from PIL import Image

def chunk_image_into_tiles(image: Image.Image, output_dir: Path, rows: int = 2, columns: int = 3, overlap: int = 30):
    output_dir.mkdir(parents=True, exist_ok=True)
    width, height = image.size
    base_w, base_h = math.ceil(width / columns), math.ceil(height / rows)
    chunks, chunk_id = [], 1

    for r in range(rows):
        for c in range(columns):
            # Expand interior tile edges by `overlap` pixels so border text/objects aren't severed
            x1 = max(0, c * base_w - (overlap if c > 0 else 0))
            y1 = max(0, r * base_h - (overlap if r > 0 else 0))
            x2 = min(width, (c + 1) * base_w + (overlap if c < columns - 1 else 0))
            y2 = min(height, (r + 1) * base_h + (overlap if r < rows - 1 else 0))
            tile = image.crop((x1, y1, x2, y2))
            tile_path = output_dir / f"image_chunk_{chunk_id:02d}.png"
            tile.save(tile_path)
            chunks.append({"chunk_id": chunk_id, "bounding_box": (x1, y1, x2, y2), "path": str(tile_path)})
            chunk_id += 1
    return chunks
```

### Pattern E: Table Chunking & Embedding-Friendly Serialization (`Chunking_Masterclass_Practical.ipynb` Cells 51–57)
```python
import pandas as pd

def chunk_table_by_rows(table: pd.DataFrame, chunk_size: int, overlap: int = 0) -> list[pd.DataFrame]:
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(table), step):
        chunk = table.iloc[start : start + chunk_size].copy()
        if chunk.empty:
            break
        chunks.append(chunk)
        if start + chunk_size >= len(table):
            break
    return chunks

# Category-based grouping & wide-table column splitting (always repeat join key Order_ID!)
category_chunks = {cat: grp.reset_index(drop=True) for cat, grp in sales_table.groupby("Category")}
column_chunks = {
    "product_info": sales_table[["Order_ID", "Product", "Category"]],
    "sales_metrics": sales_table[["Order_ID", "Quantity", "Revenue_USD"]],
}

def serialize_table_chunk(table: pd.DataFrame, table_name: str) -> str:
    # Always include table name and column labels so embeddings preserve field semantics
    records = [f"Table: {table_name}"]
    for row_num, (_, row) in enumerate(table.iterrows(), start=1):
        fields = [f"{col}: {row[col]}" for col in table.columns]
        records.append(f"Row {row_num}:\n" + "\n".join(fields))
    return "\n\n".join(records)
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Double-escaped newline bugs in `Chunking_Methods.ipynb` (Cells 50 & 65):**
  - Cell 50 (`content_aware_chunking`) writes `text.split("\\n\\n")` and `"\\n\\n".join(...)` instead of `"\n\n"`, so real blank lines are never matched and chunks get joined with literal `\n\n` characters.
  - Cell 65 (`semantic_chunking`) writes `re.sub(r"\\n+", " ", text)` instead of `r"\n+"`, leaving real newlines intact before sentence splitting.
- **Variable overwrite breaks `MarkdownHeaderTextSplitter` (`Chunking_Methods.ipynb` Cells 6, 9, 58):** Cell 6 defines the multi-heading Markdown sample `document`, then Cell 9 overwrites `document` with plain text from `llama2-research-paper.pdf` (no `#`/`##` headings). Running top-to-bottom causes Cell 58 (`MarkdownHeaderTextSplitter`) to return a single unsplit document unless you restore the Markdown sample.
- **TF-IDF fallback is lexical, NOT semantic (`Chunking_Methods.ipynb` Cell 64):** If `SentenceTransformer` cannot load, the helper falls back to `TfidfVectorizer` so the notebook still runs—do not mistake TF-IDF word-overlap distances for true semantic embeddings in production.
- **NLTK tokenizer downloads (`Chunking_Masterclass_Practical.ipynb` Cell 32):** `NLTKTextSplitter` requires downloading both `punkt` and `punkt_tab` on newer NLTK versions.
- **`CharacterTextSplitter` can exceed `chunk_size`:** Because it splits strictly on one separator (`"\n\n"`), any single paragraph longer than `chunk_size` is kept intact rather than force-sliced.
- **Chunk statistics do NOT prove retrieval quality (`Chunking_Methods.ipynb` Section 10 & 12):** `chunk_stats()` only compares counts/lengths. Always evaluate against real domain questions checking: *(1) answer present, (2) enough context, (3) minimal unrelated noise, (4) acceptable duplication, (5) fits embedding token limit*.
- **Top Production Pitfalls (from the instructor's 10 Common Mistakes):** Never split headings away from their content, never split tables without preserving headers/join keys, never slice code mid-function/class, never strip useful metadata, avoid excessive overlap, don't embed SQL tables for exact aggregations, and never jump to semantic/agentic chunking without first benchmarking `RecursiveCharacterTextSplitter`.

---

## 5. Active Recall Self-Check

1. **You have three data sources: (a) a 500-page compliance PDF, (b) a collection of 300-character customer FAQs, and (c) a SQL `orders` table queried for monthly revenue totals by region. Which should be chunked, and which should skip chunking?**
   <details><summary>Answer</summary>
   Only **(a) the 500-page PDF** should be chunked (exceeds context window, multi-topic, needs semantic retrieval). **(b) 300-char FAQs** are already atomic logical records that fit easily in context, and **(c) the SQL `orders` table** should be queried via SQL generation for exact totals/aggregations rather than embedded into a vector DB.
   </details>

2. **A long technical Markdown handbook has `#` and `##` sections where several `##` sections are 4,000+ characters long. How do you preserve heading metadata without creating oversized chunks?**
   <details><summary>Answer</summary>
   Use the **Two-Stage Production Pattern**: Stage 1 runs `MarkdownHeaderTextSplitter` (capturing `Header 1`/`Header 2`/`Header 3` into `Document.metadata`), and Stage 2 passes those header documents into `RecursiveCharacterTextSplitter.split_documents(header_docs)` so every sub-chunk stays bounded while inheriting its parent heading metadata.
   </details>

3. **In `Chunking_Methods.ipynb`'s semantic chunking pipeline, why do we embed sliding sentence windows (`buffer_size=1`) instead of single sentences, and what happens if we lower `breakpoint_percentile` from `90` to `50`?**
   <details><summary>Answer</summary>
   Sliding windows (`S1+S2`, `S1+S2+S3`, ...) prevent noisy spikes from short/pronoun-heavy sentences by giving each embedding local context. Lowering `breakpoint_percentile` from `90` to `50` lowers the distance threshold, triggering **more breakpoints** and producing **more, smaller chunks** (higher percentile → fewer breakpoints → larger chunks).
   </details>

4. **How does Parent-Child Chunking solve the classic RAG trade-off between small chunks and large chunks?**
   <details><summary>Answer</summary>
   Small chunks (`chunk_size=140`) yield sharp, focused embeddings for accurate retrieval but lack surrounding explanation; large chunks (`chunk_size=420`) give the LLM rich context but dilute vector similarity. Parent-Child embeds and searches **child chunks** tagged with `parent_id`, then retrieves and sends the full **parent chunk** to the LLM.
   </details>

5. **You need to index (a) a wide 12-column PDF sales table and (b) a high-resolution architectural blueprint into a multimodal RAG system. What chunking rules prevent information loss for each?**
   <details><summary>Answer</summary>
   (a) For the wide table, split by logical column groups while **repeating a shared join key** (like `Order_ID`) in every group—or group by business category (`groupby`)—and serialize with explicit `Table:` + `Column: Value` labels (`serialize_table_chunk`). (b) For the blueprint, use overlapping grid tiles (`chunk_image_into_tiles` with `overlap` and `bounding_box` metadata) and store **both** the **full image** (global context) and **tiles** (local detail).
   </details>

6. **Identify two concrete bugs/gotchas in `Chunking_Methods.ipynb`: why does `content_aware_chunking` (Cell 50) fail to split paragraphs, and why can `CharacterTextSplitter(separator="\n\n", chunk_size=300)` return a 500-character chunk?**
   <details><summary>Answer</summary>
   (1) Cell 50 uses double-escaped `text.split("\\n\\n")` (matching literal `\n\n` characters instead of real blank lines `"\n\n"`), so the entire text is treated as one giant paragraph. (2) `CharacterTextSplitter` is single-separator-driven—if a single paragraph contains no `"\n\n"` and is 500 chars long, it is not recursively subdivided like `RecursiveCharacterTextSplitter` would do.
   </details>

---

## 6. Visual / Handwritten Reference Files

The PDF in `Notes/Day - 36 Chunking/` was inspected with PyMuPDF (`fitz`) and confirmed to be a **100% image-only handwritten scan (0 extractable text characters)**, so its contents were not guessed. Review it visually alongside these notes:

- [Class-35-Chuking-Handwritten-notes.pdf](../../Notes/Day%20-%2036%20Chunking/Class-35-Chuking-Handwritten-notes.pdf) — `Notes/Day - 36 Chunking/Class-35-Chuking-Handwritten-notes.pdf` *(15 pages, 15 images, 0 text chars)*
