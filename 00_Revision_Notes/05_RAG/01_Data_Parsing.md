# Module 05 — RAG: Data Parsing

## 1. Overview & Source Map

Data Parsing is **Stage 1** of the RAG ingestion pipeline (`Raw Sources → Parsing / Loading → Document(page_content, metadata) / Clean Markdown → Chunking → Embeddings → Vector DB → Retriever → LLM Answer`). Because downstream chunkers and embedding models only see the text produced here, parsing quality directly bottlenecks retrieval accuracy—dropped tables, scrambled reading order, or skipped scanned images cannot be recovered later. This module progresses from **LangChain's unified Document Loaders** to a **manual multi-library complex PDF stack**, a **local layout-aware Docling pipeline**, and a **cloud agentic LlamaParse pipeline**.

### Primary Sources Read (151 Cells Total)
| # | Notebook | Cells (MD / Code) | Focus |
| :--- | :--- | :--- | :--- |
| 1 | [01_data_parsing_using_langchain.ipynb](../../05_RAG/01_Data_Parsing/01_data_parsing_using_langchain.ipynb) | 53 (12 / 41) | LangChain loader taxonomy (7 categories) + 8 hands-on loaders |
| 2 | [02_complex_data_parsing.ipynb](../../05_RAG/01_Data_Parsing/02_complex_data_parsing.ipynb) | 39 (20 / 19) | Part I: `fitz` + `pdfplumber` + `pytesseract` → typed `Document`s; Part II: Basic `docling` + chunking bridge |
| 3 | [03_data_parsing_docling.ipynb](../../05_RAG/01_Data_Parsing/03_data_parsing_docling.ipynb) | 30 (11 / 19) | Production-configured local `docling` (`PdfPipelineOptions`, OCR, tables, pictures, multi-format export) |
| 4 | [04_data_parsing_llama_parser.ipynb](../../05_RAG/01_Data_Parsing/04_data_parsing_llama_parser.ipynb) | 29 (13 / 16) | Cloud agentic parsing via `llama_cloud.LlamaCloud` (`tier="agentic"`, tables, images, XLSX) |

### Matching `Notes/` Folders Checked
- `Notes/Day - 30 RAG Introduction/` → `Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf` *(image-only/handwritten — listed in Section 6)*
- `Notes/Day - 31 Data-Parsing-for-RAG/` → *(currently empty directory)*
- `Notes/Day - 32 Data Parsing part-2/` → `Class-31-handwritten-notes.pdf` *(image-only/handwritten — listed in Section 6)*

---

## 2. Conceptual Deep Dive (Notebook by Notebook)

### End-to-End Data Parsing Architecture

```text
                     RAW DATA SOURCES
  ┌────────────────────────────────────────────────────────┐
  │ Plain Text / MD / HTML / DOCX / CSV / JSON / Web URLs  │
  │ Complex PDFs (multi-column, tables, scans, images)     │
  └──────────────────────────┬─────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┬────────────────────┐
         ▼                   ▼                   ▼                    ▼
  [NB 1] LangChain     [NB 2] Manual       [NB 3] Local         [NB 4] Cloud
  Document Loaders     Multi-Lib Stack     Docling Engine       LlamaParse API
  ────────────────     ───────────────     ──────────────       ──────────────
  Connectors over      PyMuPDF (fitz)      DocumentConverter    LlamaCloud SDK
  pypdf, docx2txt,     + pdfplumber        + PdfPipelineOptions files.create()
  unstructured, jq     + pytesseract       (OCR, TableStruct,   parsing.parse()
                       + pandas            Layout, ReadingOrd)  tier="agentic"
         │                   │                   │                    │
         └───────────────────┴───────────────────┴────────────────────┘
                                       │
                                       ▼
                        STANDARDIZED RAG OUTPUTS
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ • LangChain Document(page_content, metadata)  [page/table/image typed]  │
  │ • Clean RAG-Ready Markdown (rag_ready_document.md, referenced images)   │
  │ • Structured JSON Records (page_records, table_records, image_records)  │
  │ • Tabular Exports (CSV, Markdown, HTML, XLSX) + Categorized PNG Assets  │
  └────────────────────────────────────┬────────────────────────────────────┘
                                       ▼
        Chunking ──► Embeddings ──► Vector Database ──► Retriever ──► LLM
```

---

### Notebook 1: `01_data_parsing_using_langchain.ipynb` — LangChain Connectors & `Document` Abstraction

LangChain Document Loaders act as **connectors** that wrap underlying parsing libraries (`pypdf`, `docx2txt`, `unstructured`, `jq`, etc.) and normalize every source into one uniform object:

```python
Document(
    page_content="actual extracted text",
    metadata={"source": "file name or data source"}  # plus page, row, URL, title, etc.
)
```

Because every loader emits `list[Document]`, any data source plugs directly into the exact same downstream chunking, embedding, and retrieval pipeline.

#### 7 Loader Categories Surveyed
| Category | Example Loaders Covered | Primary Use Case |
| :--- | :--- | :--- |
| **1. File-Based** | `TextLoader`, `PyPDFLoader`, `PyMuPDFLoader`, `PDFPlumberLoader`, `UnstructuredPDFLoader`, `Docx2txtLoader`, `UnstructuredWordDocumentLoader`, `CSVLoader`, `UnstructuredCSVLoader`, `UnstructuredExcelLoader`, `UnstructuredHTMLLoader`, `BSHTMLLoader`, `UnstructuredMarkdownLoader`, `JSONLoader`, `TomlLoader`, `UnstructuredPowerPointLoader`, `SRTLoader`, `NotebookLoader` | Local documents, spreadsheets, transcripts, notebooks |
| **2. Website / Web** | `WebBaseLoader`, `RecursiveUrlLoader`, `SitemapLoader`, `AsyncHtmlLoader`, `BSHTMLLoader`, `UnstructuredURLLoader`, `NewsURLLoader` | Docs sites, articles, sitemaps → RAG |
| **3. Database** | `SQLDatabaseLoader`, `DuckDBLoader`, `SnowflakeLoader`, `CouchbaseLoader`, `TiDBLoader`, `SurrealDBLoader` | Convert SQL / DB rows into individual `Document`s |
| **4. Cloud Storage** | `S3DirectoryLoader`, `S3FileLoader`, `AzureBlobStorageContainerLoader`, `AzureBlobStorageFileLoader`, `GoogleCloudStorageDirectoryLoader`, `GoogleCloudStorageFileLoader`, `TencentCOSDirectoryLoader`, `TencentCOSFileLoader`, `DropboxLoader`, `SharePointLoader` | Ingest files directly from cloud buckets / SharePoint |
| **5. Productivity / Workspace** | `NotionDirectoryLoader`, `ConfluenceLoader`, `SlackDirectoryLoader`, `GoogleDriveLoader`, `MicrosoftOneDriveLoader`, `GitHubIssuesLoader`, `GitLoader`, `TrelloLoader`, `AirtableLoader` | Internal company knowledge base (Notion + Slack + Drive) |
| **6. Audio / Video** | `YoutubeLoader`, `GenericLoader + Audio Parser`, `AssemblyAILoader`, `TencentASRLoader` | Extract transcripts from videos / recordings → RAG |
| **7. Email / Chat** | `GMailLoader`, `OutlookMessageLoader`, `TelegramChatFileLoader`, `TelegramChatApiLoader`, `WhatsAppChatLoader`, `SlackDirectoryLoader` | Support / messaging history ingestion |

#### 8 Hands-On Loaders Implemented (`langchain_community.document_loaders`)
| Loader | Input | Output Granularity | Key Metadata & Notes |
| :--- | :--- | :--- | :--- |
| `PyPDFLoader` | `.pdf` | 1 `Document` per page | `source`, `page`; fast for simple digital PDFs, weak on scans/complex tables |
| `TextLoader` | `.txt` | 1 `Document` per file | `source`; reads raw plain text directly |
| `CSVLoader` | `.csv` | **1 `Document` per row** | `source`, `row`; formats `column: value` pairs inside `page_content` |
| `JSONLoader` | `.json` | 1 `Document` per `jq` match | Requires `jq_schema` (e.g., `".[]"`); set **`text_content=False`** when `jq` returns dicts/objects rather than strings |
| `UnstructuredHTMLLoader` | `.html` | 1 `Document` (default) | Strips HTML tags and extracts readable text |
| `Docx2txtLoader` | `.docx` | 1 `Document` per file | Extracts paragraphs, tables, and text from Word docs |
| `UnstructuredMarkdownLoader` | `.md` | 1 `Document` (default) | Reads Markdown while retaining structural context |
| `WebBaseLoader` | URL string | 1 `Document` per URL | `source` (URL), `title`, `description`; scrapes live webpage text |

---

### Notebook 2: `02_complex_data_parsing.ipynb` — Manual Multi-Library Complex PDF Stack & Docling Intro

Real-world enterprise PDFs mix selectable text, scanned pages/invoices, multi-row tables, and embedded charts/images. Basic `PyPDFLoader` misses scanned text, breaks table alignment, and ignores embedded images.

#### Part I: Manual Multi-Library Pipeline (`fitz` + `pdfplumber` + `pytesseract` + `pandas`)
1. **Text, Full-Page Raster OCR & Embedded Images (`fitz` / PyMuPDF + `pytesseract`):**
   - `page.get_text("text")` extracts native selectable text plus page dimensions and image count.
   - `page.get_pixmap(matrix=fitz.Matrix(2, 2))` renders each page at **2x scale** to PNG so Tesseract OCR reads small fonts more reliably.
   - `page.get_images(full=True)` → `doc.extract_image(xref)` saves every embedded image to disk and runs `run_ocr_on_image(...)`, a safe `try/except` wrapper returning `[OCR_SKIPPED_OR_FAILED: ...]` if Tesseract isn't installed/configured.
2. **Table Extraction (`pdfplumber` + `pandas`):**
   - `page.extract_tables()` detects tabular grids per page, strips whitespace from string cells, builds `pd.DataFrame(cleaned_table[1:], columns=cleaned_table[0])` (falling back to `pd.DataFrame(cleaned_table)` if columns mismatch), and serializes both `df.to_markdown(index=False)` and `df.to_csv(index=False)`.
3. **Typed LangChain `Document` Streams:**
   - Rather than flattening everything into one blob, the notebook constructs **three typed `Document` streams** distinguished by `metadata["content_type"]`:
     - `"page_text_plus_ocr"` (selectable text + full-page OCR + `page_number`, `image_count`, `page_image_path`)
     - `"table"` (Markdown table + `page_number`, `table_index`)
     - `"image"` (embedded image OCR text + `page_number`, `image_index`, `image_path`, `image_ext`)
4. **Audit & Persistence:** Writes `page_records.json`, `image_records.json`, `table_records.json`, `rag_ready_documents.md`, and `extracted_tables.md`.

#### Part II: Basic Automated Parsing with `docling` + Chunking Bridge
- Replaces the manual multi-library pipeline with `DocumentConverter().convert(PDF_PATH)` → `docling_doc.export_to_markdown()`.
- Exports structured JSON using a version-resilient fallback (`export_to_dict()` → `model_dump()` → `str(docling_doc)`).
- Wraps the full Markdown in a single `Document(page_content=markdown_text, metadata={"source": PDF_PATH, "parser": "docling", "content_type": "full_document_markdown"})`.
- Demonstrates (commented-out) downstream preparation with Markdown-aware `RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200, separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""])`, JSONL chunk export, and a **keyword verification check** (verifying terms like `"Appendix A"`, `"Scanned Tax Invoice"`, `"Retention Heatmap"` survived parsing).

---

### Notebook 3: `03_data_parsing_docling.ipynb` — Production-Configured Local Docling Pipeline

Notebook 3 moves from default `DocumentConverter()` to explicit **pipeline configuration** and **multi-artifact extraction** via Docling's unified `DoclingDocument` object (which models Text, Headings, Tables, Pictures, Page Info, and Reading Order).

- **Pipeline Configuration (`PdfPipelineOptions` bound via `PdfFormatOption`):**
  - `do_ocr = True` (+ optional `TesseractCliOcrOptions(tesseract_cmd=..., lang=["eng"], force_full_page_ocr=False)` — setting `force_full_page_ocr=False` keeps native selectable text and triggers OCR only where needed; `True` forces OCR over entire pages).
  - `do_table_structure = True` + `TableStructureOptions(do_cell_matching=True)` — detects table grids and matches extracted PDF text cells into their exact rows/columns.
  - `images_scale = 2.0`, `generate_page_images = True`, `generate_picture_images = True` — required so page/table/picture images are rendered at 2x resolution and actually populated in memory.
- **Six Export Artifacts from `docling_document`:**
  1. **JSON (`parsed_docling_output.json`):** `docling_document.export_to_dict()` (full structured elements + bounding boxes).
  2. **RAG-Ready Markdown (`rag_ready_document.md`):** `docling_document.save_as_markdown(path, image_mode=ImageRefMode.REFERENCED)` — saves images as external files and links them rather than embedding giant base64 strings.
  3. **Plain Text (`extracted_text.txt`):** `docling_document.export_to_markdown(strict_text=True)` for lightweight NLP/search.
  4. **Page PNGs:** iterate `docling_document.pages.items()` → `page.image.pil_image.save(..., format="PNG")`.
  5. **Tables (CSV + MD + PNG):** iterate `docling_document.tables` → `table.export_to_dataframe(doc=docling_document)` + `table.get_image(docling_document)`.
  6. **Pictures (PNG):** iterate `docling_document.iterate_items()` → filter `isinstance(element, PictureItem)` → `element.get_image(docling_document)`.

---

### Notebook 4: `04_data_parsing_llama_parser.ipynb` — Cloud Agentic Parsing with LlamaParse (`LlamaCloud`)

LlamaParse offloads OCR, layout analysis, table reconstruction, image detection, and reading-order detection to **LlamaCloud** via the `llama_cloud.LlamaCloud` SDK (`LLAMA_CLOUD_API_KEY` loaded via `dotenv`).

- **Two-Step Cloud Workflow:**
  1. **Upload:** `uploaded_file = client.files.create(file=PDF_PATH, purpose="parse")`
  2. **Parse Job:** `result = client.parsing.parse(file_id=uploaded_file.id, tier="agentic", version="latest", output_options=..., processing_options=..., expand=[...], verbose=True, timeout=600)`
- **Key Configuration Controls:**
  - `tier="agentic"` — designed for complex layouts with tables, scans, images, and mixed columns.
  - `output_options`:
    - `markdown.tables.output_tables_as_markdown = True` — renders tables cleanly inside Markdown.
    - `tables_as_spreadsheet.enable = True` — auto-generates a downloadable Excel workbook (`.xlsx`) of all parsed tables.
    - `images_to_save = ["screenshot", "embedded", "layout"]` — saves full-page screenshots, embedded graphics, and detected layout regions.
  - `processing_options`: `ocr_parameters.languages = ["en"]`.
  - `expand`: explicitly opts into returned payload sections (`text`, `text_full`, `markdown`, `markdown_full`, `items`, `metadata`, `job_metadata`, `images_content_metadata`, `xlsx_content_metadata`).
- **Structured Post-Processing & Resilience:**
  - Saves `llamaparse_raw_result.json` and `job_info.json` for auditing/debugging.
  - Falls back from `result.markdown_full` to joining successful `result.markdown.pages` (`"\n\n---\n\n"`); tracks per-page `success`, `header`, `footer`, `error`, and `metadata` in `page_records.json`.
  - Extracts tables from `result.items.pages` where `item.type == "table"` into `.csv`, `.md`, `.html`, `table_records.json`, and Pandas DataFrames (`pd.read_csv(io.StringIO(csv_text))` with fallback to `rows`).
  - Streams time-limited **presigned URLs** (`download_file(..., timeout=120)`) to download categorized images (preserving `bbox`, `category`, `content_type`) and the auto-generated `all_extracted_tables.xlsx`.

---

### Master Comparison & Decision Matrix

| Parser / Loader | Best For | Key Strengths | Limitations | Local vs. API / Cost | When to Choose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Simple LangChain File Loaders** (`TextLoader`, `PyPDFLoader`, `CSVLoader`, `JSONLoader`, `Docx2txtLoader`, `UnstructuredHTMLLoader`, `UnstructuredMarkdownLoader`) | Clean `.txt`, `.csv`, `.json`, `.docx`, `.html`, `.md`, simple digital `.pdf` | Zero boilerplate; emits `Document(page_content, metadata)` directly; row/jq-level granularity (`CSVLoader`, `JSONLoader`) | `PyPDFLoader` misses scanned text, mangles complex tables, drops embedded images & layout order | **Local / Free** | Standard digital files without complex layouts, scans, or dense tables |
| **`WebBaseLoader`** | Live web pages & documentation URLs | Quick URL-to-`Document` scraping with URL/title/description metadata | Static HTML scraping; no JS rendering or recursive crawling (use `RecursiveUrlLoader`/`SitemapLoader` for multi-page sites) | **Local client / Network** (Free) | Ingesting individual static web pages/articles into RAG |
| **Custom Local Stack** (`fitz` + `pdfplumber` + `pytesseract` + `pandas`) | Full-control local PDF pipelines needing custom heuristics | Complete control over DPI (`Matrix(2, 2)`), separate typed `Document` streams (`page_text_plus_ocr`, `table`, `image`), zero API cost | High boilerplate; needs system Tesseract binary; `pdfplumber` struggles on borderless/merged tables; concatenating text + OCR can duplicate text | **Local / Free** | Strict offline/privacy environments where you need custom per-element routing without heavy ML models |
| **Docling** (`DocumentConverter` + `PdfPipelineOptions`) | Complex local PDFs with tables, headings, scans, and figures | Unified `DoclingDocument` with reading order, layout analysis, `do_cell_matching=True` tables, hybrid OCR (`force_full_page_ocr=False`), `ImageRefMode.REFERENCED` Markdown, CSV/PNG exports | Heavier local compute/model footprint than `PyPDFLoader`; OCR still needs Tesseract if using `TesseractCliOcrOptions`; SDK method drift (`export_to_dict` vs `model_dump`) | **Local / Free** (compute cost only) | **Default choice for complex private/local PDFs** that cannot be uploaded to external cloud APIs |
| **LlamaParse (`LlamaCloud`, `tier="agentic"`)** | Messy, scanned, multi-column, table-heavy enterprise PDFs | Highest turnkey layout/table fidelity; auto-generates `.xlsx` table workbook + categorized `screenshot`/`embedded`/`layout` images + headers/footers + per-page status | Requires `LLAMA_CLOUD_API_KEY`; uploads files to external cloud (privacy/compliance check); network latency (`timeout=600`); per-page API cost; presigned URLs require streaming download | **Cloud API / Usage-based** | Complex PDFs where maximum parsing accuracy matters and cloud processing is permitted |

---

## 3. Core Implementation Patterns

### Pattern A: Grouped LangChain Document Loaders (Notebook 1)
```python
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    JSONLoader,
    Docx2txtLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
)

# 1. PDF (1 Document per page) & CSV (1 Document per row with column names)
pdf_docs = PyPDFLoader("data/sample_document.pdf").load()
csv_docs = CSVLoader("data/sample_data.csv").load()

# 2. JSON: jq_schema=".[]" iterates array items;
# text_content=False is REQUIRED when jq returns JSON objects/dicts (not strings)
json_docs = JSONLoader(
    "data/sample_data.json",
    jq_schema=".[]",
    text_content=False,
).load()

# 3. DOCX, HTML, Markdown, and Web URL
docx_docs = Docx2txtLoader("data/sample_document.docx").load()
html_docs = UnstructuredHTMLLoader("data/sample_page.html").load()
md_docs = UnstructuredMarkdownLoader("data/sample.md").load()
web_docs = WebBaseLoader("https://www.geeksforgeeks.org/dsa/dsa-tutorial-learn-data-structures-and-algorithms/").load()

# Every loader returns list[Document(page_content=..., metadata=...)]
print(pdf_docs[0].metadata)
print(pdf_docs[0].page_content[:300])
```

### Pattern B: Manual Complex PDF Pipeline (`fitz` + `pdfplumber` + `pytesseract` → Typed `Document`s, Notebook 2 Part I)
```python
import fitz  # PyMuPDF
import pdfplumber
import pandas as pd
from PIL import Image
from pathlib import Path
from langchain_core.documents import Document

def run_ocr_on_image(image_path: Path) -> str:
    """Safe OCR wrapper so missing Tesseract doesn't crash the pipeline."""
    try:
        import pytesseract
        return pytesseract.image_to_string(Image.open(image_path)).strip()
    except Exception as e:
        return f"[OCR_SKIPPED_OR_FAILED: {e}]"

def extract_text_and_images(pdf_path: str, page_img_dir: Path, img_dir: Path):
    doc = fitz.open(pdf_path)
    page_records, image_records = [], []

    for idx, page in enumerate(doc):
        page_num = idx + 1
        text = page.get_text("text").strip()

        # Matrix(2, 2) renders at 2x resolution for cleaner OCR on small text
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        page_img_path = page_img_dir / f"page_{page_num:03d}.png"
        pix.save(str(page_img_path))

        page_records.append({
            "page_number": page_num,
            "text": text,
            "ocr_text": run_ocr_on_image(page_img_path),
            "image_count": len(page.get_images(full=True)),
            "page_image_path": str(page_img_path),
        })

        # Extract embedded images via xref and run OCR on each
        for img_idx, img in enumerate(page.get_images(full=True), start=1):
            base = doc.extract_image(img[0])
            img_path = img_dir / f"page_{page_num:03d}_image_{img_idx}.{base['ext']}"
            img_path.write_bytes(base["image"])
            image_records.append({
                "page_number": page_num,
                "image_index": img_idx,
                "image_path": str(img_path),
                "image_ext": base["ext"],
                "image_ocr_text": run_ocr_on_image(img_path),
            })
    doc.close()
    return page_records, image_records

def extract_tables(pdf_path: str):
    table_records = []
    with pdfplumber.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf.pages):
            for t_idx, table in enumerate(page.extract_tables() or [], start=1):
                if not table:
                    continue
                cleaned = [[c.strip() if isinstance(c, str) else c for c in row] for row in table]
                # Fallback avoids crashes when header length != row width
                try:
                    df = pd.DataFrame(cleaned[1:], columns=cleaned[0])
                except Exception:
                    df = pd.DataFrame(cleaned)
                table_records.append({
                    "page_number": idx + 1,
                    "table_index": t_idx,
                    "markdown": df.to_markdown(index=False),
                    "csv": df.to_csv(index=False),
                })
    return table_records

# Standardize into typed LangChain Documents (content_type: page_text_plus_ocr | table | image)
table_docs = [
    Document(
        page_content=f"TABLE FOUND ON PAGE {t['page_number']}\n\n{t['markdown']}",
        metadata={"source": "doc.pdf", "page_number": t["page_number"], "content_type": "table", "table_index": t["table_index"]},
    )
    for t in extract_tables("doc.pdf")
]
```

### Pattern C: Configured Local Docling Pipeline + Markdown Chunking Bridge (Notebooks 2 Part II & 3)
```python
import json
from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableStructureOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ImageRefMode, PictureItem
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Configure PDF pipeline options
pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = True
# Optional explicit Tesseract CLI config (force_full_page_ocr=False keeps selectable text + OCRs only where needed)
# pipeline_options.ocr_options = TesseractCliOcrOptions(
#     tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
#     lang=["eng"],
#     force_full_page_ocr=False,
# )
pipeline_options.do_table_structure = True
pipeline_options.table_structure_options = TableStructureOptions(
    do_cell_matching=True,  # Maps PDF text cells back into detected table grid
)
pipeline_options.images_scale = 2.0
pipeline_options.generate_page_images = True     # Required so page.image is not None
pipeline_options.generate_picture_images = True  # Required so PictureItem.get_image() is not None

# 2. Convert PDF
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
)
docling_doc = converter.convert(Path("doc.pdf")).document

# 3. Export RAG-ready Markdown (REFERENCED avoids base64 image bloat in Markdown)
out_dir = Path("docling_parsed_output")
out_dir.mkdir(parents=True, exist_ok=True)
docling_doc.save_as_markdown(out_dir / "rag_ready_document.md", image_mode=ImageRefMode.REFERENCED)

# Plain text & JSON (version-safe export_to_dict -> model_dump fallback)
(out_dir / "extracted_text.txt").write_text(docling_doc.export_to_markdown(strict_text=True), encoding="utf-8")
doc_dict = docling_doc.export_to_dict() if hasattr(docling_doc, "export_to_dict") else docling_doc.model_dump()
(out_dir / "parsed_docling_output.json").write_text(json.dumps(doc_dict, indent=2, ensure_ascii=False), encoding="utf-8")

# 4. Export Tables (CSV + MD + PNG) and Pictures (PNG)
for i, table in enumerate(docling_doc.tables, start=1):
    df = table.export_to_dataframe(doc=docling_doc)
    df.to_csv(out_dir / f"table_{i:03d}.csv", index=False)
    (out_dir / f"table_{i:03d}.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    if (tbl_img := table.get_image(docling_doc)) is not None:
        tbl_img.save(out_dir / f"table_{i:03d}.png", format="PNG")

for idx, (element, _level) in enumerate(docling_doc.iterate_items(), start=1):
    if isinstance(element, PictureItem) and (pic := element.get_image(docling_doc)) is not None:
        pic.save(out_dir / f"picture_{idx:03d}.png", format="PNG")

# 5. Optional downstream RAG bridge (Markdown-header-aware chunking from NB 2 Part II)
full_doc = Document(
    page_content=docling_doc.export_to_markdown(),
    metadata={"source": "doc.pdf", "parser": "docling", "content_type": "full_document_markdown"},
)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""],
)
chunks = splitter.split_documents([full_doc])
```

### Pattern D: Cloud Agentic LlamaParse (`LlamaCloud`) Pipeline (Notebook 4)
```python
import io, os, re, requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from llama_cloud import LlamaCloud

load_dotenv()
client = LlamaCloud(api_key=os.getenv("LLAMA_CLOUD_API_KEY"))

# 1. Upload file to LlamaCloud
uploaded_file = client.files.create(file=Path("doc.pdf"), purpose="parse")

# 2. Run agentic parsing job (expand controls which sections are returned)
result = client.parsing.parse(
    file_id=uploaded_file.id,
    tier="agentic",      # Best for mixed layouts, tables, scans, images
    version="latest",
    output_options={
        "markdown": {"tables": {"output_tables_as_markdown": True}},
        "tables_as_spreadsheet": {"enable": True},           # Generates downloadable .xlsx
        "images_to_save": ["screenshot", "embedded", "layout"],
    },
    processing_options={"ocr_parameters": {"languages": ["en"]}},
    expand=[
        "text", "text_full", "markdown", "markdown_full",
        "items", "metadata", "job_metadata",
        "images_content_metadata", "xlsx_content_metadata",
    ],
    verbose=True,
    timeout=600,         # Agentic multi-page parsing can take several minutes
)

# 3. Extract full Markdown with safe per-page fallback
full_markdown = result.markdown_full or "\n\n---\n\n".join(
    getattr(p, "markdown", "")
    for p in (result.markdown.pages if result.markdown else [])
    if getattr(p, "success", True)
)

# 4. Extract detected tables from result.items.pages
for page in (result.items.pages if result.items else []):
    if not getattr(page, "success", True):
        continue
    for item in page.items:
        if getattr(item, "type", None) == "table":
            csv_text = getattr(item, "csv", "") or ""
            df = pd.read_csv(io.StringIO(csv_text)) if csv_text else pd.DataFrame(item.rows[1:], columns=item.rows[0])

# 5. Stream presigned URLs (images & auto-generated XLSX workbook)
def download_file(url: str, output_path: Path, timeout: int = 120) -> bool:
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    return True

for img in (result.images_content_metadata.images if result.images_content_metadata else []):
    safe_name = re.sub(r'[<>:"/\\|?*]', "_", Path(img.filename).name)  # Windows-safe filename
    if img.presigned_url:
        download_file(img.presigned_url, Path("llamaparse_output/extracted_images") / (img.category or "other") / safe_name)
```

---

## 4. Gotchas, Edge Cases & Production Notes

- **`JSONLoader` requires `text_content=False` for object arrays (NB 1):** When `jq_schema=".[]"` yields JSON objects/dicts instead of plain strings, omitting `text_content=False` raises an error. Setting `text_content=False` stringifies each JSON object into `page_content`.
- **Variable typo in Notebook 1 (Cells 42–43):** Cell 42 initializes `md_loader = UnstructuredMarkdownLoader(...)`, while Cell 43 calls `mk_loader.load()`. Use consistent `md_loader` in your own code.
- **Selectable text + OCR duplication (NB 2):** Combining `page["text"]` and `page["ocr_text"]` unconditionally on digital PDFs duplicates every word, inflating embedding costs and skewing retrieval scores. In production, gate OCR on low selectable-text character count—or use Docling's `force_full_page_ocr=False`.
- **Tesseract OS binary dependency & sentinel leakage (NB 2 & NB 3):** Both `pytesseract` and `TesseractCliOcrOptions` require the native Tesseract binary (`C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows). NB 2's safe wrapper returns `"[OCR_SKIPPED_OR_FAILED: ...]"` on error—filter out error sentinels before embedding so failure strings are not indexed into your vector DB.
- **Irregular/merged table rows break `DataFrame(rows[1:], columns=rows[0])` (NB 2 & NB 4):** Always keep the fallback (`pd.DataFrame(cleaned_table)` in `pdfplumber`, or `pd.read_csv(io.StringIO(csv_text))` in LlamaParse) inside a `try/except` block.
- **Docling silent `None` images & Markdown base64 bloat (NB 3):**
  - `page.image`, `table.get_image(doc)`, and `PictureItem.get_image(doc)` return `None` unless `generate_page_images=True` and `generate_picture_images=True` are set on `PdfPipelineOptions`.
  - Always pass `image_mode=ImageRefMode.REFERENCED` to `save_as_markdown(...)`; embedding raw base64 images inline bloats Markdown files and ruins downstream chunking/token budgets.
- **Docling SDK serialization drift (NB 2):** Different Docling versions expose `export_to_dict()` vs `model_dump()`. Keep the fallback pattern from NB 2 Cell 35.
- **LlamaParse cloud/API production realities (NB 4):**
  - **Privacy & cost:** `client.files.create(...)` uploads documents to LlamaCloud—verify data governance before sending confidential PDFs.
  - **Latency & payload size:** Agentic parsing can take minutes (`timeout=600`), and response objects only include fields explicitly requested in `expand=[...]`.
  - **Partial page failures:** Individual pages can fail even when the job completes—always check `getattr(page, "success", True)` and log `page.error` in `page_records.json`.
  - **Presigned URLs & Windows paths:** Image and XLSX download links are time-limited presigned URLs; stream them promptly (`stream=True`, 1 MB chunks) and sanitize filenames with `re.sub(r'[<>:"/\\|?*]', "_", ...)` on Windows.
- **Metadata discipline for RAG:** Preserving `source`, `page_number`, `content_type` (`page_text_plus_ocr` / `table` / `image`), `table_index`, and `bbox` enables metadata filtering (e.g., searching only tables) and accurate page citations.

---

## 5. Active Recall Self-Check

1. **You have a JSON file containing a list of product dictionaries (`[{"id": 1, "name": "...", "specs": {...}}, ...]`). You load it with `JSONLoader("products.json", jq_schema=".[]")` and it throws an error. Why, and how does `CSVLoader` differ for tabular files?**
   <details><summary>Answer</summary>
   `JSONLoader` expects `jq_schema` to return strings by default (`text_content=True`). Because `".[]"` returns JSON dicts/objects, you must pass `text_content=False` so LangChain stringifies each object into `Document.page_content`. By contrast, `CSVLoader` automatically emits one `Document` per CSV row with `column: value` text and `row` metadata—no schema expression needed.
   </details>

2. **A regulated healthcare client needs to parse 500 scanned PDFs containing dense lab-result tables, and documents cannot leave their on-premise network. Which parser from this module should you choose, and which 3 `PdfPipelineOptions` settings are essential?**
   <details><summary>Answer</summary>
   Choose **Docling** (`DocumentConverter` with `PdfFormatOption`), because it runs 100% locally (unlike LlamaParse, which uploads to LlamaCloud) and preserves layout, reading order, and tables far better than `PyPDFLoader`. Essential `PdfPipelineOptions`: `do_ocr = True` (with `TesseractCliOcrOptions(..., force_full_page_ocr=False)` for hybrid text+OCR), `do_table_structure = True`, and `TableStructureOptions(do_cell_matching=True)`.
   </details>

3. **In your Docling script, `docling_document.pages[1].image` and `element.get_image(docling_document)` both return `None`, and your exported Markdown file is unexpectedly 18 MB for a 5-page PDF. What two mistakes caused this?**
   <details><summary>Answer</summary>
   (1) You forgot to enable `pipeline_options.generate_page_images = True` and `pipeline_options.generate_picture_images = True` (plus `images_scale = 2.0`), so Docling did not render/store image assets. (2) You exported Markdown without `image_mode=ImageRefMode.REFERENCED`, causing images to be embedded inline as huge base64 strings instead of external file links.
   </details>

4. **In Notebook 2 Part I, combining `page["text"]` and `page["ocr_text"]` into `content_type="page_text_plus_ocr"` works on scanned pages, but hurts retrieval quality on born-digital pages. Why, and how do Notebook 2 vs. Notebook 3 address this?**
   <details><summary>Answer</summary>
   On born-digital pages, both native extraction (`page.get_text("text")`) and full-page OCR (`Matrix(2, 2)` + `pytesseract`) extract the same words, duplicating every passage and polluting chunks/embeddings. In a manual pipeline (NB 2), gate OCR so it only runs when selectable text is sparse/empty (and never index `[OCR_SKIPPED_OR_FAILED: ...]` strings); in Docling (NB 3), set `force_full_page_ocr=False` so selectable text is kept and OCR only targets image/scanned regions.
   </details>

5. **You are using LlamaParse (`LlamaCloud`) on a multi-column financial report and want: (a) Markdown with clean tables for RAG, (b) an Excel workbook of all tables for analysts, and (c) separate folders for page screenshots vs. embedded charts. Which parameters in `client.parsing.parse(...)` enable this, and how do you retrieve the files?**
   <details><summary>Answer</summary>
   Use `tier="agentic"` with `output_options={"markdown": {"tables": {"output_tables_as_markdown": True}}, "tables_as_spreadsheet": {"enable": True}, "images_to_save": ["screenshot", "embedded", "layout"]}` and include `"markdown_full"`, `"items"`, `"images_content_metadata"`, and `"xlsx_content_metadata"` in `expand`. Then stream-download each image's `presigned_url` routed by `image.category` and download the XLSX `presigned_url` from `result.result_content_metadata`.
   </details>

6. **Compare the two RAG-preparation strategies shown in Notebook 2: creating separate typed `Document` streams (`page_text_plus_ocr`, `table`, `image`) vs. exporting one full Docling Markdown document and splitting with `RecursiveCharacterTextSplitter`. When is each preferable?**
   <details><summary>Answer</summary>
   **Separate typed `Document` streams (NB 2 Part I)** preserve strict boundaries around tables and image OCR and allow metadata filtering (`content_type == "table"`), preventing a chunker from slicing mid-table. **Single Docling Markdown + Markdown-aware `RecursiveCharacterTextSplitter`** (using `separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""]`) is much simpler and preserves cross-element reading order (headings + surrounding prose + inline table), making it ideal when narrative context around tables matters.
   </details>

---

## 6. Visual / Handwritten Reference Files

The PDFs in the matching `Notes/` folders were inspected with PyMuPDF (`fitz`) and confirmed to be **100% image-only handwritten scans (0 extractable text characters)**, so their contents were not guessed. Review them visually alongside these notes:

- [Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf](../../Notes/Day%20-%2030%20RAG%20Introduction/Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf) — `Notes/Day - 30 RAG Introduction/Class-29-handwritten-notes-04-July-2026-RAG-Intro.pdf` *(11 pages, 11 images, 0 text chars)*
- `Notes/Day - 31 Data-Parsing-for-RAG/` — *(empty folder; no files present)*
- [Class-31-handwritten-notes.pdf](../../Notes/Day%20-%2032%20Data%20Parsing%20part-2/Class-31-handwritten-notes.pdf) — `Notes/Day - 32 Data Parsing part-2/Class-31-handwritten-notes.pdf` *(3 pages, 3 images, 0 text chars)*
