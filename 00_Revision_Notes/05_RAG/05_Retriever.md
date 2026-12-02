# Module 05 — RAG: Retrievers & Advanced Retrieval Architectures

## 1. Overview & Source Map

The **Retriever** is the "librarian" of a RAG pipeline (`Vector Store → Retriever → LLM`): it does not generate the final answer itself, but converts a user query into the highest-signal context chunks. This module builds from foundational vector search (`similarity`, `mmr`, `similarity_score_threshold`) and metadata pre-filtering up to full production multi-stage retrieval: **Hybrid Search (BM25 + Dense RRF)**, **Query Transformations (Rewriting, Expansion/Multi-Query, Decomposition, HyDE)**, **Sentence Window & Parent Document Retrieval**, **Multi-Hop LangGraph Retrieval**, **Cross-Encoder Reranking**, and **Contextual Compression**.

### Primary Sources Read (286 Notebook Cells + 28-Page Reference Guide)
| # | Source | Size / Cells | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [retriever.ipynb](../../05_RAG/05_Retriever/retriever.ipynb) | 122 cells (35 MD / 87 Code) | Metadata enrichment (`identify_section`), Chroma DB setup, `similarity`, `mmr`, `similarity_score_threshold`, distance math, pre- vs. post-filtering, BM25 + Dense `EnsembleRetriever` (RRF), Query Rewriting/Expansion/Decomposition, `CrossEncoderReranker` + Hybrid Reranking |
| 2 | [retriever_advance.ipynb](../../05_RAG/05_Retriever/retriever_advance.ipynb) | 164 cells (39 MD / 125 Code) | Problem-to-technique matrix, **HyDE**, **Multi-Query**, **Sentence Window Retrieval** (`WINDOW_SIZE=3`), **Parent Document Retrieval** (`InMemoryStore`), **Multi-Hop LangGraph** (`StateGraph`), Weighted RRF vs. manual Min-Max Score Fusion, **Contextual Compression** (`LLMChainExtractor`) |
| 3 | [Retriever-Guide.pdf](../../05_RAG/05_Retriever/Retriever-Guide.pdf) / [Retriever-Guide-updated.pdf](../../05_RAG/05_Retriever/Retriever-Guide-updated.pdf) | 11 pages (20,198 chars, identical text) | Core theory: similarity metrics, metadata filtering, pre vs. post filtering, query transforms, reranking (monoBERT/duoBERT), multimodal retrievers |
| 4 | [retriever-updated.pdf](../../Notes/Day%20-%2037%20Retriever/retriever-updated.pdf) / [retriever-updated-handwritten.pdf](../../Notes/Day%20-%2037%20Retriever/retriever-updated-handwritten.pdf) | 28 pages (45,550 chars, identical text) | Expanded superset of the 11-page guide adding HyDE, Multi-Query, Parent Doc vs. Sentence Window, Multi-Hop, Weighted Fusion vs. RRF, worked MMR math, Contextual Compression (`EmbeddingsFilter`, `LLMListwiseRerank`), and the full `langchain_classic` import reference |

---

## 2. Conceptual Deep Dive

### Complete Production Multi-Stage Retrieval Stack

```text
                           USER QUERY
                                │
                                ▼
       ┌──────────────────────────────────────────────────┐
       │ 1. Query Understanding & Security Pre-Filtering  │  (tenant, role, section, year)
       └────────────────────────┬─────────────────────────┘
                                ▼
       ┌──────────────────────────────────────────────────┐
       │ 2. Query Transformation                          │  Rewrite | Multi-Query | HyDE | Decompose
       └────────────────────────┬─────────────────────────┘
                                ▼
       ┌──────────────────────────────────────────────────┐
       │ 3. First-Stage Retrieval (Fast & Broad Recall)   │  BM25 (Sparse) + Dense / MMR / Threshold
       │    (or Sentence Window / Parent Doc / Multi-Hop) │  (Fetch broad pool: e.g. Top 15–20 each)
       └────────────────────────┬─────────────────────────┘
                                ▼
       ┌──────────────────────────────────────────────────┐
       │ 4. Result Fusion                                 │  Weighted RRF (EnsembleRetriever)
       │                                                  │  or Min-Max Normalized Score Fusion
       └────────────────────────┬─────────────────────────┘
                                ▼
       ┌──────────────────────────────────────────────────┐
       │ 5. Second-Stage Reranking (Precision Reordering) │  CrossEncoderReranker (ms-marco-MiniLM-L6-v2)
       │    [Content unchanged — order improves: Top 5]   │  or LLMListwiseRerank
       └────────────────────────┬─────────────────────────┘
                                ▼
       ┌──────────────────────────────────────────────────┐
       │ 6. Contextual Compression (Trim Irrelevant Text) │  LLMChainExtractor / EmbeddingsFilter
       │    [1,000 words -> 120 query-relevant words]     │
       └────────────────────────┬─────────────────────────┘
                                ▼
                               LLM ──► Grounded Final Answer
```

---

### 2.1 Core Search Modes, Distance Metrics & Metadata Filtering (`retriever.ipynb` §§1–6)

- **`vector_store.as_retriever(search_type=..., search_kwargs=...)`:**
  - `similarity` — standard top-`k` nearest neighbors.
  - `mmr` (**Maximal Marginal Relevance**) — balances query relevance against inter-chunk diversity to avoid near-duplicate results (e.g., returning 4 diverse Python topics instead of *Python Tutorial Part 1, 2, 3, 4*). Fetches `fetch_k` candidates (e.g., `20`), picks the top relevant doc first, then iteratively selects the next doc maximizing:
    $$\text{MMR}(D_i) = \lambda \cdot \text{Sim}(D_i, Q) - (1 - \lambda) \cdot \max_{D_j \in S} \text{Sim}(D_i, D_j)$$
    where `lambda_mult = 1.0` = pure relevance and `lambda_mult = 0.0` = pure diversity (`0.5` balances both).
  - `similarity_score_threshold` — returns up to `k` chunks **only** if they pass `score_threshold` (e.g., `0.64`).
- **Distance Metrics:** Cosine Similarity (*highest wins*), Euclidean L2 (*lowest wins*), Dot / Inner Product (*highest wins*; mathematically identical to Cosine Similarity when vectors are L2-normalized—proved programmatically in `retriever.ipynb` Cell 49).
- **Pre-Filtering vs. Post-Filtering:**
  - **Pre-Filtering (`Filter first → Search later`):** Applies exact (`{"section": "fine_tuning"}`), range (`{"year": {"$gte": 2024}}`), or boolean (`$and`/`$eq`) constraints *before* vector search. Essential for **tenant isolation and RBAC security** (unauthorized docs never enter candidates) and guarantees full top-`k` within the allowed subset.
  - **Post-Filtering (`Search first → Filter later`):** Fetches top-`k` globally, then drops non-matching docs in Python. Risks returning fewer than `k` (or `0`) results and leaks unauthorized docs into intermediate candidates.

---

### 2.2 Sparse, Dense, Hybrid & Result Fusion (`retriever.ipynb` §7; `retriever_advance.ipynb` §§8–9)

- **Sparse (`BM25Retriever`):** Exact lexical token matching—excels on acronyms, IDs, dates, and jargon (`"Grouped-Query Attention GQA 70B"`).
- **Dense (`VectorStoreRetriever`):** Semantic vector search—excels when user wording differs from document phrasing.
- **Hybrid (`EnsembleRetriever`) & Fusion Distinction:**
  - **Simple Merge (No Fusion):** Concatenating lists lets one retriever dominate with no principled ranking—avoid in production.
  - **Reciprocal Rank Fusion (RRF) / Weighted RRF (`EnsembleRetriever`):** Combines **rank positions** (scale-invariant—no score normalization needed!):
    $$\text{RRF\_Score}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)} \quad (k \approx 60)$$
    - Equal weights (`[1.0, 1.0]` or `[0.5, 0.5]`) = standard RRF; custom weights (`[0.4, 0.6]` or `[0.7, 0.3]`) = **Weighted RRF**.
  - **True Score-Based Weighted Fusion:** Combines **normalized scores** (`0.4 * norm_bm25 + 0.6 * norm_dense`). Because BM25 scores are unbounded while cosine scores lie in `[0, 1]`, you must manually apply **Min-Max Normalization** (`(x - min) / (max - min)`) before weighting.

---

### 2.3 Query Transformations & Multi-Hop Retrieval (`retriever.ipynb` §8; `retriever_advance.ipynb` §§3, 4, 7)

| Technique | Mechanism | Primary Goal | When to Use |
| :--- | :--- | :--- | :--- |
| **Query Rewriting** | LCEL chain (`ChatPromptTemplate \| llm \| StrOutputParser`) + chat history | Resolve ambiguous pronouns into 1 standalone query | Conversational RAG follow-ups (*"What did Meta do after that?"*) |
| **Query Expansion / Multi-Query** | `MultiQueryRetriever.from_llm(..., include_original=True)` or Pydantic `ExpandedQueryOutput` | Boost **recall** across 3–4 paraphrased variations | Vocabulary mismatch / single-phrasing bias |
| **HyDE (`HypotheticalDocumentEmbedder`)** | LLM generates 1 hypothetical answer → embed it → `similarity_search_by_vector` | Improve **semantic matching** (answer-to-document space) | Short/abstract queries lacking document terminology |
| **Query Decomposition** | Pydantic `DecomposedQueryOutput` → **parallel** independent sub-queries → merge & deduplicate | Answer multi-part or comparative questions | *"Compare Llama 2 pretraining vs. fine-tuning and explain safety"* |
| **Multi-Hop (LangGraph `StateGraph`)** | **Sequential dependent** hops: `hop1_retrieve → summarize_hop1 → generate_hop2_query → hop2_retrieve → generate_final_answer` | Bridge facts across disparate sections where Hop 2 depends on Hop 1 | *"Who founded the company that developed Llama 2?"* (Hop 1 → Meta → Hop 2 → founders); or `GraphVectorStoreRetriever(search_type="traversal")` for graph corpora |

---

### 2.4 Decoupling Search vs. Context Granularity (`retriever_advance.ipynb` §§5–6)

- **Sentence Window Retrieval *(custom in LangChain — no built-in class)*:**
  - *Index:* Split pages into individual sentences; store only the single sentence in `page_content` (embedded for razor-sharp matching) and store `±WINDOW_SIZE` (`3`) surrounding sentences in `metadata["sentence_window"]`.
  - *Retrieve:* Match the best sentence vector, then replace `page_content` with `metadata["sentence_window"]` before passing to the LLM.
- **Parent Document Retrieval (`ParentDocumentRetriever`):**
  - *Index:* Split docs with `parent_splitter` (`2000/200`, stored in `docstore = InMemoryStore()`) and `child_splitter` (`400/50`, embedded in Chroma with `metadata["doc_id"]` pointing to the parent).
  - *Retrieve:* Search small child chunks → look up `doc_id` → return the full parent section to the LLM (*"Search small, return big"*).

---

### 2.5 Second-Stage Precision: Reranking vs. Contextual Compression

> **Crisp Mental Model (from 28-page guide):** *Retriever **finds** documents → Reranker **reorders** them (content unchanged) → Contextual Compression **trims** irrelevant text inside them.*

- **Bi-Encoder vs. Cross-Encoder Reranking (`retriever.ipynb` §9):**
  - First-stage **Bi-Encoders** embed query and document *independently* (fast enough for millions of chunks, approximate ranking).
  - Second-stage **Cross-Encoders** (`cross-encoder/ms-marco-MiniLM-L6-v2` via `CrossEncoderReranker(top_n=5)`) process `[Query + Candidate Document]` *jointly* through full cross-attention—far more accurate, so apply only to a bounded candidate pool (e.g., Hybrid top-15 each → Rerank → Top 5).
  - Reranking paradigms: **Pointwise** (`monoBERT`, scores each doc independently), **Pairwise** (`duoBERT`, compares pairs), **Listwise** (`LLMListwiseRerank`, orders candidates jointly).
- **Contextual Compression (`ContextualCompressionRetriever`, `retriever_advance.ipynb` §10):**
  - Why not simply reduce `k`? If Document 1 is 1,000 tokens and only 20 tokens answer the question, lowering `k` still sends 980 irrelevant tokens. Compression trims the chunk itself!
  - Three compressor options: **`LLMChainExtractor.from_llm(llm)`** (LLM extracts only query-relevant snippets; highest precision, highest latency/cost), **`EmbeddingsFilter(similarity_threshold=0.75)`** (drops weak chunks via embeddings; no LLM call, faster/cheaper), or **`CrossEncoderReranker`**.
- **Multimodal Retrievers (PDF p. 11):** Embed compatible modalities (text, images) into a shared vector space for text-to-image, image-to-text, and image-to-image retrieval.

---

### Master Problem-to-Technique & LangChain Import Matrix

| Problem Observed | Recommended Technique | Exact LangChain Class & Import |
| :--- | :--- | :--- |
| Exact IDs, acronyms, dates missed | Sparse BM25 | `BM25Retriever` (`langchain_community.retrievers`) |
| Repetitive / duplicate top-`k` chunks | MMR (`fetch_k`, `lambda_mult`) | `vector_store.as_retriever(search_type="mmr")` |
| Need exact + semantic matching (scale-free) | Hybrid + Weighted RRF | `EnsembleRetriever` (`langchain_classic.retrievers`) |
| Short/abstract query misses doc wording | HyDE | `HypotheticalDocumentEmbedder` (`langchain_classic.chains.hyde.base`) |
| Single phrasing misses relevant chunks | Multi-Query Retrieval | `MultiQueryRetriever` (`langchain_classic.retrievers.multi_query`) |
| Next search depends on first search's result | Multi-Hop Retrieval | Custom **LangGraph `StateGraph`** *(no built-in class)* |
| Small chunks match well but lack context | Parent Document / Sentence Window | `ParentDocumentRetriever` (`langchain_classic.retrievers`) / Custom metadata swap |
| Good candidates, wrong top-5 order | Cross-Encoder / Listwise Rerank | `CrossEncoderReranker`, `LLMListwiseRerank` (`langchain_classic.retrievers.document_compressors`) + `HuggingFaceCrossEncoder` (`langchain_community.cross_encoders`) |
| Retrieved chunks bloated with noise | Contextual Compression | `ContextualCompressionRetriever` (`langchain_classic.retrievers`) + `LLMChainExtractor` / `EmbeddingsFilter` |
| Graph-structured corpus traversal | Graph Traversal | `GraphVectorStoreRetriever` (`langchain_community.graph_vectorstores`) |

---

## 3. Core Implementation Patterns

### Pattern A: Core Vector Retrievers & Compound Pre-Filtering (`retriever.ipynb` Cells 29–55)
```python
# 1. MMR (diverse results) & Score Thresholding (reject weak hits)
mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5},  # 0.5 balances relevance & diversity
)
threshold_retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 10, "score_threshold": 0.64},
)

# 2. Compound Metadata Pre-Filter (Chroma $and / $eq — filters BEFORE vector search)
filtered_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 4,
        "filter": {
            "$and": [
                {"section": {"$eq": "fine_tuning"}},
                {"year": {"$eq": 2023}},
                {"organization": {"$eq": "Meta"}},
            ]
        },
    },
)
```

### Pattern B: Hybrid Search (Weighted RRF) + Cross-Encoder Reranking (`retriever.ipynb` Cells 67–118)
```python
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# Stage 1: Broad Hybrid Candidate Pool (BM25 + Dense via Weighted RRF)
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 15
dense_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 15})

hybrid_candidates = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.4, 0.6],  # Weighted Reciprocal Rank Fusion (use [1.0, 1.0] for unweighted RRF)
)

# Stage 2: Cross-Encoder Reranker scores [Query + Candidate] jointly -> keeps Top 5
cross_encoder = HuggingFaceCrossEncoder(
    model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)
reranker = CrossEncoderReranker(model=cross_encoder, top_n=5)

hybrid_reranking_retriever = ContextualCompressionRetriever(
    base_retriever=hybrid_candidates,
    base_compressor=reranker,
)
final_docs = hybrid_reranking_retriever.invoke("How did Meta improve Llama 2-Chat helpfulness and safety?")
```

### Pattern C: Query Transformations & HyDE (`retriever.ipynb` §§8.1–8.3; `retriever_advance.ipynb` §§3–4)
```python
from typing import List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.chains.hyde.base import HypotheticalDocumentEmbedder

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

# 1. Multi-Query Retrieval (generates paraphrased queries + merges unique docs)
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=dense_retriever, llm=llm, include_original=True
)

# 2. Query Decomposition via Structured Output (parallel atomic sub-queries)
class DecomposedQueryOutput(BaseModel):
    sub_queries: List[str] = Field(description="Independent atomic search queries.")

decomp_llm = llm.with_structured_output(DecomposedQueryOutput)
# Invoke prompt | decomp_llm -> retrieve per sub_query -> deduplicate by chunk_id

# 3. HyDE: LLM generates hypothetical answer -> embed -> search by vector
hyde_embeddings = HypotheticalDocumentEmbedder.from_llm(
    llm=llm, base_embeddings=embeddings, prompt_key="web_search"
)
hyde_vector = hyde_embeddings.embed_query("How does Llama 2 improve safety?")
hyde_docs = vector_store.similarity_search_by_vector(embedding=hyde_vector, k=4)
```

### Pattern D: Sentence Window & Parent Document Retrieval (`retriever_advance.ipynb` §§5–6)
```python
import re
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers import ParentDocumentRetriever

# 1. Sentence Window (custom): embed single sentence, store +-WINDOW_SIZE in metadata
WINDOW_SIZE = 3
sentence_docs = []
for page_doc in pages:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", page_doc.page_content.strip()) if s.strip()]
    for idx, sent in enumerate(sents):
        window = " ".join(sents[max(0, idx - WINDOW_SIZE) : min(len(sents), idx + WINDOW_SIZE + 1)])
        meta = {**page_doc.metadata, "sentence_index": idx, "sentence_window": window}
        sentence_docs.append(Document(page_content=sent, metadata=meta))  # Only single sentence embedded!
# On retrieval: swap matched_doc.page_content with matched_doc.metadata["sentence_window"]

# 2. Parent Document Retriever: search small child (400), return large parent (2000)
parent_retriever = ParentDocumentRetriever(
    vectorstore=parent_vector_store,   # Stores embedded child chunks + metadata["doc_id"]
    docstore=InMemoryStore(),          # Stores parent chunks (use persistent store in production!)
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50),
    parent_splitter=RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200),
)
# parent_retriever.add_documents(batch)  # Batch with 429 retry
```

### Pattern E: Multi-Hop Agentic Retrieval with LangGraph (`retriever_advance.ipynb` §7)
```python
from typing import TypedDict, List
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END

class MultiHopState(TypedDict):
    original_query: str
    hop1_query: str
    hop1_documents: List[Document]
    hop1_summary: str
    hop2_query: str
    hop2_documents: List[Document]
    final_answer: str

builder = StateGraph(MultiHopState)
builder.add_node("hop1_retrieve", hop1_retrieve)            # Retrieve initial evidence
builder.add_node("summarize_hop1", summarize_hop1)          # LLM extracts what was found vs. missing
builder.add_node("generate_hop2_query", generate_hop2_query)# LLM writes targeted follow-up query
builder.add_node("hop2_retrieve", hop2_retrieve)            # Retrieve second-hop evidence
builder.add_node("generate_final_answer", generate_final_answer)  # Synthesize Hop 1 + Hop 2

builder.add_edge(START, "hop1_retrieve")
builder.add_edge("hop1_retrieve", "summarize_hop1")
builder.add_edge("summarize_hop1", "generate_hop2_query")
builder.add_edge("generate_hop2_query", "hop2_retrieve")
builder.add_edge("hop2_retrieve", "generate_final_answer")
builder.add_edge("generate_final_answer", END)

multi_hop_graph = builder.compile()
```

### Pattern F: Contextual Compression (`retriever_advance.ipynb` §10)
```python
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

# LLMChainExtractor inspects each retrieved chunk and keeps ONLY query-relevant snippets
compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_retriever=vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4}),
    base_compressor=compressor,
)
compressed_docs = compression_retriever.invoke("How does Llama 2 improve safety?")
# For faster/cheaper compression without LLM calls, swap LLMChainExtractor for EmbeddingsFilter(embeddings, similarity_threshold=0.75)
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **`langchain_classic` import split:** Advanced retrievers and compressors (`EnsembleRetriever`, `MultiQueryRetriever`, `ParentDocumentRetriever`, `ContextualCompressionRetriever`, `LLMChainExtractor`, `EmbeddingsFilter`, `CrossEncoderReranker`, `LLMListwiseRerank`, `HypotheticalDocumentEmbedder`) live under **`langchain_classic`**, while `BM25Retriever` and `HuggingFaceCrossEncoder` live in `langchain_community`.
- **`EnsembleRetriever` ≠ score-based weighted fusion:** Passing `weights=[0.4, 0.6]` weights **Reciprocal Rank Fusion** positions, not raw similarity scores.
- **Candidate-pool bug in manual Score Fusion (`retriever_advance.ipynb` Cell 134):** `candidate_rows` only iterates over `dense_scored_results` (`k=10`) and looks up BM25 scores for those 10 IDs—meaning strong BM25 exact-keyword hits outside Dense top-10 are silently excluded! Always union Dense top-`k` and BM25 top-`k`, and min-max normalize *both* score lists before applying weights.
- **`ParentDocumentRetriever` volatile `InMemoryStore` & duplicate ingestion (`retriever_advance.ipynb` Cells 79, 82, 94):** Child vectors persist on disk in Chroma, but `InMemoryStore()` loses parent chunks on restart (causing `doc_id` lookups to return empty). Use a persistent docstore in production. Also note Cell 94 re-runs `parent_retriever.add_documents(batch)` already executed in Cell 82, duplicating child chunks.
- **HyDE `llm_chain` input key typo (`retriever_advance.ipynb` Cell 23 vs. Cell 34):** With `prompt_key="web_search"`, direct chain invocation expects `{"QUESTION": query}` (Cell 23), whereas Cell 34's markdown snippet writes `{"query": query}` (raises `KeyError`). Also beware HyDE on proprietary internal codes/IDs—hallucinated hypothetical text can steer vector search off target.
- **Minor notebook copy-paste artifacts:** `retriever_advance.ipynb` Cell 3 markdown mentions `langchain_openai` / OpenAI key while code uses `langchain_google_genai` / `GOOGLE_API_KEY`; `retriever.ipynb` Cells 89 & 97 comments say `ChatOpenAI` while wrapping Gemini; `retriever_advance.ipynb` Cell 7 mixes `r"..."` with `\\`.
- **Latency & cost stacking:** Multi-Query (`1` LLM call + `N` searches), HyDE (`1` LLM call + embed), Multi-Hop (multiple LLM + retrieval turns), Cross-Encoders (`O(k)` joint forward passes), and `LLMChainExtractor` (`1` LLM call *per retrieved chunk*) multiply latency. Always bound candidate pools (`k=15–20 → top_n=5`), deduplicate by deterministic `chunk_id`, and consider `EmbeddingsFilter` when LLM compression is too slow/costly.

---

## 5. Active Recall Self-Check

1. **You are building a multi-tenant HR & Finance RAG system where employees must NEVER retrieve Finance or other tenants' documents. Why must you use Pre-Filtering (`filter={"$and": [...]}`) instead of Post-Filtering?**
   <details><summary>Answer</summary>
   **Pre-filtering** (`Filter first → Search later`) restricts the candidate space *before* similarity search, preventing unauthorized documents from ever entering intermediate candidates and ensuring you still receive a full top-`k` of permitted docs. **Post-filtering** (`Search first → Filter later`) risks returning too few (or zero) results when top global hits belong to other departments and violates strict RBAC/tenant isolation.
   </details>

2. **A teammate says `EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])` computes `0.4 * bm25_score + 0.6 * cosine_score`. Are they right? What bug exists in `retriever_advance.ipynb` Cell 134's manual score fusion?**
   <details><summary>Answer</summary>
   No—`EnsembleRetriever` performs **Weighted Reciprocal Rank Fusion** ($\sum \frac{w_r}{k + \text{rank}_r(d)}$), which combines *rank positions* rather than raw scores (making it scale-invariant). In Cell 134's manual score fusion, `candidate_rows` only loops over Dense top-10 results, so pure-keyword BM25 hits outside Dense top-10 are silently dropped (and `dense_score` isn't min-max normalized alongside BM25).
   </details>

3. **Match each user query scenario to the best retrieval strategy (`HyDE`, `Multi-Query`, `Query Decomposition`, `Multi-Hop LangGraph`): (a) Short vague query missing domain terms, (b) User phrases concept differently from docs, (c) *"Compare X pretraining and Y safety"*, (d) *"Who founded the company that built Llama 2?"***
   <details><summary>Answer</summary>
   (a) **HyDE** (generates a document-like hypothetical answer for semantic alignment); (b) **Multi-Query** (generates 3–4 paraphrases to boost recall); (c) **Query Decomposition** (splits into independent parallel sub-queries); (d) **Multi-Hop LangGraph** (sequential dependent hops—Hop 2 needs *"Meta"* discovered in Hop 1).
   </details>

4. **How do `CrossEncoderReranker` and `ContextualCompressionRetriever` (`LLMChainExtractor`) differ, and why can't you replace Contextual Compression by simply lowering `k`?**
   <details><summary>Answer</summary>
   **Reranking** reorders candidates using joint `[Query + Doc]` cross-attention without altering chunk text (a 1,000-word chunk stays 1,000 words). **Contextual Compression** trims irrelevant sentences *inside* each chunk (1,000 words → 120 relevant words). Lowering `k` cannot remove noise embedded inside the #1 relevant chunk itself.
   </details>

5. **Compare `ParentDocumentRetriever` vs. Sentence Window Retrieval, and explain what breaks if you restart your app when using `ParentDocumentRetriever` with persistent Chroma + `InMemoryStore()`.**
   <details><summary>Answer</summary>
   **Parent Document Retrieval** embeds small child chunks (`400`) and fetches larger parent chunks (`2000`) from a separate `docstore` via `doc_id`; **Sentence Window Retrieval** (custom in LangChain) embeds single sentences and swaps in `metadata["sentence_window"]` (`±3` sentences). With persistent Chroma + `InMemoryStore()`, restarting wipes the RAM `InMemoryStore` while child vectors remain on disk, breaking `doc_id` lookups unless you use a persistent docstore.
   </details>

6. **Your top-4 similarity results all come from the same repetitive paragraph. How does MMR fix this, and what do `fetch_k=20`, `k=4`, and `lambda_mult=0.5` control?**
   <details><summary>Answer</summary>
   MMR first fetches `fetch_k=20` relevant candidates, selects the single most relevant doc, then iteratively picks remaining docs (up to `k=4`) that maximize $\lambda \cdot \text{Sim}(D_i, Q) - (1 - \lambda) \cdot \max \text{Sim}(D_i, D_j)$, penalizing redundancy against already-selected chunks. `lambda_mult=0.5` balances relevance (`1.0`) and diversity (`0.0`).
   </details>

---

## 6. Visual / Handwritten Reference Files

All four PDFs in `05_RAG/05_Retriever/` and `Notes/Day - 37 Retriever/` were inspected with PyMuPDF (`fitz`) and confirmed to contain **full extractable text (`0` image-only PDFs skipped)**—including `retriever-updated-handwritten.pdf`, which has identical 28-page text (`45,550` chars) to `retriever-updated.pdf`. Their concepts and diagrams have been fully incorporated above; link to the canonical 28-page PDF for reference:

- [retriever-updated.pdf](../../Notes/Day%20-%2037%20Retriever/retriever-updated.pdf) / [retriever-updated-handwritten.pdf](../../Notes/Day%20-%2037%20Retriever/retriever-updated-handwritten.pdf) — `Notes/Day - 37 Retriever/` *(28 pages, 45,550 extractable text chars each)*
