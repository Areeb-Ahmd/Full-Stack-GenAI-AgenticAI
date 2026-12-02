# Module 05 — RAG: Vector Databases

## 1. Overview & Source Map

Vector Databases form the **indexing, storage, and semantic-retrieval backbone** of a RAG pipeline—converting dense chunk embeddings into fast nearest-neighbor lookups with optional metadata filtering, CRUD updates, and persistence. This module progresses from a low-level vector similarity search library (**FAISS**) to a native local/server vector database (**Chroma DB**), a fully managed serverless cloud service (**Pinecone**), and a high-performance open-source/cloud payload-indexed database (**Qdrant**).

### Primary Sources Read (155 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [FAISS.ipynb](../../05_RAG/03_Vector_Databases/FAISS/FAISS.ipynb) | 69 (20 / 49) | Cosine vs. Euclidean math, LangChain FAISS wrapper internals, index taxonomy (`Flat`, `IVF`, `HNSW`, `PQ`, `IP`/`L2`), HNSW tuning (`M`, `efConstruction`, `efSearch`), filtering, `save_local`/`load_local` |
| 2 | [Chroma_db.ipynb](../../05_RAG/03_Vector_Databases/Chroma-DB/Chroma_db.ipynb) | 32 (11 / 21) | FAISS vs. Chroma architecture, persistent collections (`hnsw:space: cosine`), batch ingestion, grounded LCEL RAG, reloading from disk, native metadata filtering |
| 3 | [pinecone.ipynb](../../05_RAG/03_Vector_Databases/Pinecone/pinecone.ipynb) | 28 (13 / 15) | FAISS vs. Chroma vs. Pinecone matrix, serverless AWS index provisioning, readiness polling, namespaces, UUID upsert, `similarity_score_threshold`, delete by ID |
| 4 | [Qdrant.ipynb](../../05_RAG/03_Vector_Databases/Qdrant/Qdrant.ipynb) | 26 (10 / 16) | Collections/Points/Payloads/Named Vectors architecture, local vs. Qdrant Cloud client, `VectorParams` (`COSINE`), payload metadata enrichment, rate-limited batch upsert |

### Matching `Notes/` Folder Checked
- `Notes/Day - 35 Vector Database Part-1/` → `Class_33_Hand_written_notes_Vector_Database_Handwritten_notes.pdf` *(13 pages, image-only/handwritten — listed in Section 6)*

---

## 2. Conceptual Deep Dive

### Storage & Indexing Architecture Comparison

```text
  [1] LANGCHAIN + FAISS (Library + Python Wrapper)
  ┌────────────────────────────────────────────────────────────────┐
  │ FAISS Index (Native C++)  ──► Numerical vectors ONLY (int IDs) │
  │ InMemoryDocstore (Python) ──► Document(page_content, metadata) │
  │ index_to_docstore_id      ──► { 0: "uuid-a", 1: "uuid-b" }     │
  └────────────────────────────────────────────────────────────────┘

  [2] CHROMA DB (Native Vector Database)
  ┌────────────────────────────────────────────────────────────────┐
  │ Collection ("llama2_collection", hnsw:space="cosine")          │
  │ ├── Unified Record: { id, embedding, document, metadata }      │
  │ ├── Vector Index:   HNSW (+ SPANN / sparse / full-text)        │
  │ └── Persistence:    Built-in persist_directory (SQLite + bin)  │
  └────────────────────────────────────────────────────────────────┘

  [3] PINECONE (Managed Cloud) & QDRANT (Points + Dual Indexes)
  ┌──────────────────────────────┐  ┌──────────────────────────────┐
  │ Pinecone Serverless Index    │  │ Qdrant Collection            │
  │ ├── Metric: cosine (AWS)     │  │ ├── Points: (ID, Dense/Sparse│
  │ ├── Namespaces (logical      │  │ │   /Named Vectors, JSON     │
  │ │   partitions per tenant)   │  │ │   Payload)                 │
  │ └── Native metadata + CRUD   │  │ ├── Vector Index:  HNSW      │
  │     (managed cloud scaling)  │  │ └── Payload Index: fast      │
  └──────────────────────────────┘  │     metadata filtering       │
                                    └──────────────────────────────┘
```

---

### 2.1 Similarity Foundations & FAISS Internals (`FAISS.ipynb`)

#### Similarity Metrics
- **Cosine Similarity (`cosine_similarity`):** Measures the angle between two vectors (`1` = identical direction, `0` = orthogonal/unrelated). Ideal for text semantics because document length doesn't distort direction.
- **Euclidean / L2 Distance (`euclidean_distances`):** Measures straight-line distance between vector endpoints (`0` = identical; smaller = more similar).
- **Inner Product (`IP` / Dot Product):** For **L2-normalized embeddings**, `Inner Product ≈ Cosine Similarity`—which is why embeddings are L2-normalized before using `IndexFlatIP` for cosine search.

#### Native FAISS vs. LangChain FAISS Wrapper
A common misconception is that FAISS stores documents and metadata. **Native FAISS only stores numerical vectors.** When using `FAISS(...)` in LangChain, the wrapper adds `InMemoryDocstore()` (to store `Document` text + metadata) and `index_to_docstore_id` (mapping integer FAISS row positions to docstore UUIDs). You can inspect both directly via `vector_store.docstore.search(docstore_id)` and `vector_store.index.reconstruct(faiss_index_id)`.

#### FAISS Index Anatomy: 3 Orthogonal Axes
FAISS index names combine three independent choices:

| Axis | Components | Meaning |
| :--- | :--- | :--- |
| **1. Search Strategy** | `Flat`, `IVF`, `HNSW` | `Flat` = exact brute-force scan; `IVF` = cluster-based search (probes top clusters); `HNSW` = multi-layer graph navigation |
| **2. Storage / Compression** | `Flat`, `PQ`, `SQ`, `RQ`, `LSH`, Binary | `Flat` = full uncompressed vectors; `PQ` (Product Quantization) / `SQ` compress vectors to save RAM (**PQ is compression, not a replacement for IVF/HNSW**—combined as `IVFPQ`, `IVFSQ`) |
| **3. Similarity Metric** | `L2`, `IP` | `METRIC_L2` (Euclidean) vs. `IP` (Inner Product / Cosine on normalized vectors) |

- **`IndexHNSWFlat`** = Graph-based search (`HNSW`) + full uncompressed vectors (`Flat`), configured in the notebook with:
  - `M = 32` — number of bi-directional neighbor links per node in the graph.
  - `efConstruction = 200` — build-time search depth (higher = better graph quality, slower indexing).
  - `efSearch = 64` — query-time search depth (higher = better recall, slightly slower queries).
- **`IndexIVFFlat`** = Cluster-based search (`IVF`) + full uncompressed vectors stored inside each cluster.
- **Persistence:** `vector_store.save_local("faiss_index")` writes the FAISS index binary plus a `pickle` file for the docstore/ID map; reloading requires `FAISS.load_local(..., allow_dangerous_deserialization=True)`.

---

### 2.2 Chroma DB (`Chroma_db.ipynb`)

> **Core distinction:** **FAISS** is a *vector indexing/search library*; **Chroma** is a *native vector database* built for RAG.

- **Unified Storage Model:** Every record in a Chroma **Collection** stores `ids`, `documents`, `metadatas`, and `embeddings` together—no external docstore or manual ID mapping.
- **Indexing & Distance:** Primarily uses **HNSW** (with broader support for SPANN and sparse/full-text retrieval); distance metric is configured via `collection_metadata={"hnsw:space": "cosine"}`.
- **Built-in Persistence & Reconnection:** Passing `persist_directory="./chroma_db_llama2"` automatically persists collections to disk; subsequent sessions reconnect by passing the same `collection_name`, `embedding_function`, and `persist_directory` without re-embedding.
- **Native Metadata Filtering:** Supports exact metadata predicates directly inside retrieval (`filter={"page": 10}`), alongside CRUD operations and client/server or hosted cloud deployment.
- **Improved RAG Chain Pattern:** Introduces `ChatPromptTemplate` with an explicit refusal fallback (*"I do not have enough information in the provided document."*), `temperature=0`, and a metadata-preserving `format_docs()` injecting `Source` and `Page`.

---

### 2.3 Pinecone (`pinecone.ipynb`)

Pinecone is a **fully managed, cloud-first vector database** designed for production-scale retrieval without managing index infrastructure.

- **Serverless Provisioning (`ServerlessSpec`):** Provisioned on cloud infrastructure (e.g., `cloud="aws"`, `region="us-east-1"`) with explicit `dimension` and `metric="cosine"`. Because cloud index creation is asynchronous, you must **poll `pc.describe_index(index_name).status["ready"]`** until `True` before connecting.
- **Indexes & Namespaces:** Instead of local collections, Pinecone partitions records inside an index using **namespaces** (e.g., `namespace="demo-documents"`), enabling clean multi-tenant or dataset isolation.
- **Native Filtering, Score Thresholds & CRUD:**
  - `add_documents(documents=..., ids=ids)` upserts records with explicit UUIDs.
  - `similarity_search(..., filter={"source": "tweet"})` applies native metadata filtering.
  - `as_retriever(search_type="similarity_score_threshold", search_kwargs={"k": 1, "score_threshold": 0.4, "filter": {"source": "news"}})` drops low-relevance hits instead of forcing top-`k` matches.
  - `vector_store.delete(ids=[ids[-1]])` deletes records directly by ID.

---

### 2.4 Qdrant (`Qdrant.ipynb`)

Qdrant is an **open-source vector database** (runnable locally on disk or as managed Qdrant Cloud) engineered for high-performance similarity search and rich JSON payload filtering.

- **Data Model (Collections → Points):** A **Collection** (analogous to a SQL table) stores **Points**, where every point has:
  1. Unique **ID** (e.g., `str(uuid4())`)
  2. One or more **Vectors** (**dense**, **sparse**, or **multiple named vectors**)
  3. **JSON Payload** (structured metadata such as `chunk_id`, `filename`, `source`, `page`)
- **Dual Indexing & Production Features:** Automatically maintains **Vector Indexes (HNSW)** for similarity search and **Payload Indexes** for fast metadata filtering, plus snapshots, replication, sharding, and **HTTP + gRPC** APIs.
- **Explicit Provisioning Workflow:** Connect via `QdrantClient(api_key=..., url=...)` (Cloud) or `QdrantClient(path=...)` (local), create the collection with `models.VectorParams(size=dimension, distance=models.Distance.COSINE)`, wrap with `QdrantVectorStore`, enrich chunk metadata before upsert, and upsert UUID-keyed points in rate-limited batches.

---

### Master 4-Way Comparison & Decision Matrix

| Feature | **FAISS** | **Chroma DB** | **Pinecone** | **Qdrant** |
| :--- | :--- | :--- | :--- | :--- |
| **Product Type** | Vector search library | Native vector database | Managed cloud vector DB | Open-source & cloud vector DB |
| **Runs Locally / Cloud** | Local only (CPU/GPU) | Local, server, or cloud | Cloud-only (serverless/managed) | Local (file/Docker) & Qdrant Cloud |
| **Index Control** | Full manual control (`Flat`, `IVF`, `HNSW`, `PQ`, `SQ`) | Database-managed (`HNSW` + SPANN/sparse) | Fully abstracted / managed | `HNSW` vector index + **Payload indexes** |
| **Vector Types** | Dense (+ binary) | Dense (+ sparse/full-text) | Dense (managed) | Dense, **sparse, and multiple named vectors** |
| **Documents & Metadata** | External wrapper (`InMemoryDocstore`) | Native inside collection | Stored as record metadata | Native JSON **Payload** per Point |
| **Metadata Filtering** | Wrapper-level (not native) | Native (`filter={...}`) | Native (`filter={...}`) | Native + dedicated Payload Indexes |
| **CRUD & Persistence** | Limited CRUD; manual `save_local` / `load_local` (pickle) | Full CRUD; automatic `persist_directory` | Full CRUD (`delete(ids=...)`); fully managed | Full upsert/update/delete; disk persistence + snapshots |
| **Partitioning Primitive** | Separate index files | Collections | Indexes & **Namespaces** | Collections (with sharding/replication) |
| **Server / API** | Build your own | Client/server REST | Managed cloud API | **HTTP & gRPC** |
| **Cost Model** | Free (compute only) | Free local / paid cloud | Usage-based cloud pricing | Free open-source / paid Qdrant Cloud |
| **When to Choose** | Custom ANN tuning, GPU acceleration, PQ compression, research | Fast local RAG apps needing native persistence & filtering | Zero-ops production cloud scale with namespaces | Production open-source/cloud RAG needing rich payload filtering, hybrid/named vectors, or gRPC |

---

## 3. Core Implementation Patterns

### Pattern A: FAISS HNSW Index, Wrapper Inspection & Local Persistence (`FAISS.ipynb`)
```python
import faiss
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
dimension = len(embedding_model.embed_query("dimension test"))  # Compute dynamically!

# Build HNSW graph index (M=neighbor links, efConstruction=build quality, efSearch=query precision)
M = 32
faiss_index = faiss.IndexHNSWFlat(dimension, M, faiss.METRIC_L2)
faiss_index.hnsw.efConstruction = 200
faiss_index.hnsw.efSearch = 64

vector_store = FAISS(
    embedding_function=embedding_model,
    index=faiss_index,
    docstore=InMemoryDocstore(),  # Holds Document objects in RAM
    index_to_docstore_id={},      # Maps FAISS int row ID -> docstore UUID
    normalize_L2=False,           # Set True if using IndexFlatIP for cosine similarity
)

vector_store.add_documents(chunks)  # Use rate-limited batch loop for large PDFs
print("Total vectors:", vector_store.index.ntotal)

# Under-the-hood inspection
doc_id = vector_store.index_to_docstore_id[0]
doc_obj = vector_store.docstore.search(doc_id)
raw_vec = vector_store.index.reconstruct(0)

# Wrapper-level metadata filter + disk persistence
filtered = vector_store.similarity_search("LangChain abstractions", k=3, filter={"source": "tweet"})
vector_store.save_local("faiss_index_llama2")

# allow_dangerous_deserialization=True is required because LangChain pickles the docstore
reloaded = FAISS.load_local(
    "faiss_index_llama2",
    embedding_model,
    allow_dangerous_deserialization=True,
)
```

### Pattern B: Persistent Chroma DB, Native Filtering & Grounded LCEL RAG (`Chroma_db.ipynb`)
```python
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Set hnsw:space="cosine" at creation time (cannot be changed retroactively)
vector_store = Chroma(
    collection_name="llama2_collection",
    embedding_function=embedding_model,
    persist_directory="./chroma_db_llama2",
    collection_metadata={"hnsw:space": "cosine"},
)
# vector_store.add_documents(documents=batch)  # Auto-persists to persist_directory
print("Stored docs:", vector_store._collection.count())

# Reconnect in a new session without re-embedding
loaded_store = Chroma(
    collection_name="llama2_collection",
    embedding_function=embedding_model,
    persist_directory="./chroma_db_llama2",
)

# Native metadata filtering (e.g., restrict search to page 10)
retriever = loaded_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5, "filter": {"page": 10}},
)

# Preserve source & page metadata in formatted context + explicit refusal fallback
def format_docs(docs):
    return "\n\n".join(
        f"Source: {d.metadata.get('source')}\nPage: {d.metadata.get('page')}\n\n{d.page_content}"
        for d in docs
    )

prompt = ChatPromptTemplate.from_template(
    'Answer ONLY from context. If missing, say "I do not have enough information in the provided document."\n\n'
    "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
)
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
rag_chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | model | StrOutputParser()
```

### Pattern C: Pinecone Serverless Provisioning, Score Threshold & Delete (`pinecone.ipynb`)
```python
import os, time
from uuid import uuid4
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "langchain-llama-index"
dimension = len(embedding_model.embed_query("dimension check"))

# 1. Provision serverless index if absent
if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

# 2. Poll until cloud index finishes provisioning (add timeout cap in production)
while not pc.describe_index(index_name).status["ready"]:
    time.sleep(2)

# 3. Wrap index in LangChain with logical namespace isolation
vector_store = PineconeVectorStore(
    index=pc.Index(index_name),
    embedding=embedding_model,
    namespace="demo-documents",
)

ids = [str(uuid4()) for _ in documents]
vector_store.add_documents(documents=documents, ids=ids)

# 4. Score-threshold retriever prevents returning irrelevant chunks on off-topic queries
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 1, "score_threshold": 0.4, "filter": {"source": "news"}},
)
docs = retriever.invoke("Stealing money from a bank is a crime")

# 5. Native CRUD deletion by vector ID
vector_store.delete(ids=[ids[-1]])
```

### Pattern D: Qdrant Cloud/Local Collection, Payload Enrichment & Upsert (`Qdrant.ipynb`)
```python
import os
from uuid import uuid4
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from langchain_qdrant import QdrantVectorStore

load_dotenv()  # Load BEFORE embedding_model.embed_query() or QdrantClient()

# Cloud client (or local file-backed: QdrantClient(path="./qdrant_data"))
client = QdrantClient(
    api_key=os.getenv("QDRANT_API_KEY"),
    url=os.getenv("QDRANT_Cluster_Endpoint"),  # Note exact env var casing used in notebook
)

COLLECTION_NAME = "company-policy-rag"
dimension = len(embedding_model.embed_query("dimension check"))

# Create collection with explicit vector size and Cosine distance
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=models.Distance.COSINE,
        ),
    )

# Enrich metadata so fields become queryable JSON payload attributes on every Point
for idx, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = idx
    chunk.metadata["filename"] = "llama2-research-paper.pdf"

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embedding_model,
)

chunk_ids = [str(uuid4()) for _ in chunks]
vector_store.add_documents(documents=chunks, ids=chunk_ids)  # Batch with 429 retry for large PDFs

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **Hardcoded vs. actual `gemini-embedding-001` dimension (`FAISS.ipynb` Cells 9/20, `pinecone.ipynb` Cell 6):** Comments state *"should be 768 for gemini-embedding-001"*, while `FAISS.ipynb` Cell 20 hardcodes `faiss.IndexFlatL2(3072)` (`gemini-embedding-001` defaults to 3072-dim). Always compute `dimension = len(embedding_model.embed_query("dimension check"))` dynamically before creating any FAISS, Pinecone, or Qdrant index.
- **`FAISS.load_local` pickle security & unassigned return (`FAISS.ipynb` Cell 44):** `allow_dangerous_deserialization=True` is required because LangChain pickles `InMemoryDocstore` + `index_to_docstore_id` alongside the FAISS index—never deserialize untrusted `.pkl` files. Also note Cell 44 omits assigning `reloaded = FAISS.load_local(...)`.
- **Deprecated `vector_store.persist()` in Chroma (`Chroma_db.ipynb` Cell 29):** Modern `langchain_chroma` / Chroma ≥ 0.4 persists automatically whenever `persist_directory` is set; calling `.persist()` raises `AttributeError` in newer releases.
- **Three subtle bugs in `Qdrant.ipynb` (Cells 10, 12, 13):**
  1. Cell 10 calls `embedding_model.embed_query("dimension check")` **before** Cell 13 runs `load_dotenv()`, which fails on a fresh kernel unless `GOOGLE_API_KEY` is already in the OS environment.
  2. Cell 12's commented local path uses `Path(__file__).parent`, which raises `NameError` inside Jupyter notebooks (`__file__` only exists in `.py` scripts—use `Path.cwd()` in notebooks).
  3. Cell 13 reads mixed-case `os.getenv("QDRANT_Cluster_Endpoint")`—a case-sensitivity trap on Linux/Docker deployments.
- **Off-topic retrieval without a score threshold (`Qdrant.ipynb` Cells 16–26):** Loading `llama2-research-paper.pdf` into `"company-policy-rag"` and querying `"What is the annual leave policy?"` still returns 4 unrelated Llama 2 chunks because plain `similarity` always returns `k` nearest neighbors. Use `similarity_score_threshold` (as in `pinecone.ipynb` Cell 26) to filter out low-similarity noise.
- **Distance metric & normalization traps:**
  - `IndexFlatIP` only equals Cosine Similarity when vectors are L2-normalized (`normalize_L2=True`).
  - Chroma's `collection_metadata={"hnsw:space": "cosine"}` must be set at **collection creation time**; changing it later requires recreating the collection.
- **FAISS post-filtering recall drop:** Because FAISS lacks a native metadata index, LangChain's `filter={"source": "tweet"}` filters after nearest-neighbor retrieval—if few matches appear in the initial candidate pool, recall suffers unless `fetch_k` is increased (whereas Chroma, Pinecone, and Qdrant filter natively).
- **Cloud polling & rate-limit caps:** Add a timeout limit to Pinecone's `while True:` readiness polling loop (`pinecone.ipynb` Cell 15) and a `max_retries` cap to the `429`/`RESOURCE_EXHAUSTED` batch ingestion loop (`Chroma_db.ipynb` Cell 14, `FAISS.ipynb` Cell 58, `Qdrant.ipynb` Cell 22).

---

## 5. Active Recall Self-Check

1. **Why is FAISS classified as a *vector search library* rather than a full vector database, and why does `FAISS.load_local(...)` require `allow_dangerous_deserialization=True`?**
   <details><summary>Answer</summary>
   Native FAISS only stores numerical vectors and runs nearest-neighbor search—it has no native document store, metadata index, collections, or server API. LangChain wraps it with Python objects (`InMemoryDocstore` + `index_to_docstore_id`) and serializes those objects using `pickle` during `save_local()`. Because unpickling arbitrary files can execute code, `load_local()` forces you to opt in via `allow_dangerous_deserialization=True`.
   </details>

2. **Decode `IndexHNSWFlat` vs. `IndexIVFFlat` vs. `IndexFlatIP` + `PQ` using the 3 FAISS axes (search strategy, storage/compression, similarity metric), and explain what `M`, `efConstruction`, and `efSearch` control.**
   <details><summary>Answer</summary>
   `IndexHNSWFlat` = graph-based search (`HNSW`) + full uncompressed vectors (`Flat`); `IndexIVFFlat` = cluster-based search (`IVF`) + uncompressed vectors; `IndexFlatIP` = exact scan (`Flat`) + Inner Product metric (equals cosine similarity if vectors are L2-normalized); `PQ` is vector compression (combined as `IVFPQ`, not a replacement for `IVF`/`HNSW`). In HNSW: `M` = bi-directional neighbor links per node, `efConstruction` = build-time graph quality, `efSearch` = query-time recall/precision depth.
   </details>

3. **You are building a local RAG app over internal PDFs where users must filter queries to a specific page (`{"page": 10}`), update/delete outdated chunks, and restart the app without re-embedding. Should you pick FAISS or Chroma DB, and why?**
   <details><summary>Answer</summary>
   Pick **Chroma DB**. It natively stores embeddings, documents, metadata, and IDs together inside collections with automatic disk persistence (`persist_directory`), native metadata filtering (`filter={"page": 10}`), and full CRUD—whereas FAISS requires manual wrapper persistence, has limited CRUD, and relies on non-native post-filtering.
   </details>

4. **A user asks `"What is the annual leave policy?"` against a vector store that only contains the Llama 2 research paper, yet `similarity_search(..., k=4)` still returns 4 chunks. Why does this happen, and how did `pinecone.ipynb` prevent it?**
   <details><summary>Answer</summary>
   Standard `similarity` search always returns the top-`k` closest vectors regardless of how low their absolute similarity score is. `pinecone.ipynb` prevents irrelevant hits by configuring `as_retriever(search_type="similarity_score_threshold", search_kwargs={"k": 1, "score_threshold": 0.4, ...})`, which discards any chunk below the threshold.
   </details>

5. **Compare how Pinecone vs. Qdrant structure data and handle production cloud deployments for a multi-tenant RAG system.**
   <details><summary>Answer</summary>
   **Pinecone** is cloud-only/serverless (`ServerlessSpec`), partitions data via **Indexes & Namespaces** (e.g., one namespace per tenant), abstracts indexing completely, and requires async readiness polling (`describe_index().status["ready"]`) after creation. **Qdrant** runs both locally and in Qdrant Cloud, organizes data into **Collections of Points** (`ID` + dense/sparse/named vectors + JSON **Payload**), pairs HNSW vector indexes with dedicated **Payload Indexes** for fast filtering, and exposes both **HTTP and gRPC** APIs with snapshots/sharding/replication.
   </details>

6. **Identify three concrete bugs/pitfalls spotted directly in the module's notebooks (`Chroma_db.ipynb`, `FAISS.ipynb`, `Qdrant.ipynb`).**
   <details><summary>Answer</summary>
   (1) `Chroma_db.ipynb` Cell 29 calls `vector_store.persist()`, which is deprecated/removed in newer `langchain_chroma` where persistence is automatic. (2) `Qdrant.ipynb` Cell 10 calls `embed_query()` before Cell 13 runs `load_dotenv()`, and Cell 12 uses `Path(__file__).parent` which raises `NameError` in Jupyter. (3) `FAISS.ipynb` Cell 20 hardcodes `faiss.IndexFlatL2(3072)` while Cell 9 comments `768`—dimension should always be computed dynamically via `len(embedding_model.embed_query("dimension check"))`.
   </details>

---

## 6. Visual / Handwritten Reference Files

The PDF in `Notes/Day - 35 Vector Database Part-1/` was inspected with PyMuPDF (`fitz`) and confirmed to be a **100% image-only handwritten scan (0 extractable text characters)**, so its contents were not guessed. Review it visually alongside these notes:

- [Class_33_Hand_written_notes_Vector_Database_Handwritten_notes.pdf](../../Notes/Day%20-%2035%20Vector%20Database%20Part-1/Class_33_Hand_written_notes_Vector_Database_Handwritten_notes.pdf) — `Notes/Day - 35 Vector Database Part-1/Class_33_Hand_written_notes_Vector_Database_Handwritten_notes.pdf` *(13 pages, 13 images, 0 text chars)*
