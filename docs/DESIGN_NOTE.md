# Design Note: Harbourlight Shipping Agency Document Archive

## 1. Corpus Summary & Parsing Architecture

The `Data/` directory contains **52 PDF files** (151 pages across **49 unique PDFs**; 3 files are exact SHA-256 duplicates: `Notification_05.pdf`, `Notification_47_2026_27_0.pdf`, and `Notification_No_07_0.pdf`).

Each PDF is routed page-by-page in [`parser.py`](../src/llm_rag_mini_project/ingestion/parser.py):

1. **Born-digital text + tables**: Extracted with `pymupdf` (`get_text`) and `pdfplumber` (`find_tables`). When a page contains tables, text blocks inside table bounding boxes are excluded from prose extraction so table rows are not indexed twice.
2. **OCR fallback (`< 40` extracted characters per page)**: Pages without a usable text layer (121 of 151 pages across the 49 unique PDFs) are rendered at 150 DPI and processed via macOS Vision (`ocr_helper.swift`, configured for `"en-US"` and `"hi-IN"` mixed scripts), with an automatic `tesseract -l eng+hin` fallback on non-macOS systems.
3. **Scanned table reconstruction**: Vision OCR returns normalized `(x, y, w, text)` bounding boxes. Rows are grouped vertically (`|Δy| <= 0.012`), sorted left-to-right, and contiguous blocks of >= 4 horizontally gapped multi-column rows (`gap >= 0.035`) are extracted as structured tables (`97` tables extracted across born-digital and scanned pages).

## 2. Document Types & Type-Aware Chunking Strategies

Documents are classified structurally in [`metadata.py`](../src/llm_rag_mini_project/ingestion/metadata.py) and chunked in [`chunker.py`](../src/llm_rag_mini_project/chunking/chunker.py):

| Document Type | Count (Docs / Chunks) | Strategy | Parameters | Why |
| --- | --- | --- | --- | --- |
| `tabular_schedule` | 8 / 368 | Row-aware + fixed-window prose | `rows_per_chunk=5`, `max_chars=900` | Preserves full rows and repeats column headers in every table chunk so tariff/HS codes stay attached to their rates and conditions. |
| `clause_document` | 5 / 46 | Clause-aware | `max_chars=1100`, `overlap=100` | Splits only at numbered/lettered clause boundaries (`1.`, `6.1`, `(a)`, `Para 2.52`), preventing mid-clause breaks across legal obligations. |
| `circular` | 8 / 19 | Fixed window with word-snap overlap | `chunk_size=800`, `overlap=120` | Clean short circulars embed well with an 800-char window and 15% overlap; overlap start snaps to word boundaries to avoid cut tokens. |
| `scanned_notice` | 28 / 102 | Fixed window with word-snap overlap | `chunk_size=800`, `overlap=120` | Handles single-column OCR'd circulars with stamps/signatures while indexing any embedded tables row-aware. |
| `bilingual_notice` | 0* | Sentence/danda-aware | `chunk_size=800`, `overlap=120` | Automatically triggered whenever Devanagari (`\u0900-\u097F`) is detected (`hi` or `en+hi`), splitting cleanly on both `.` and Hindi danda `।`. |

*\*All 49 unique PDFs in `Data/` are English (`en`); mixed English/Hindi detection, OCR (`en-US`, `hi-IN`), and danda sentence splitting are verified in [`test_pipeline.py`](../tests/test_pipeline.py).*

## 3. Chunking Experiment Justification

[`run_experiment.py`](../scripts/run_experiment.py) evaluates four chunking configurations on 10 real queries across the corpus using the same `all-MiniLM-L6-v2` ONNX embeddings (`outputs/chunking_experiment.json`):

| Config | Chunks | Avg Chars | Recall@3 | MRR@5 | Clause Boundary Integrity | Table Header Retention |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed_400_50` | 197 | 389.0 | 0.900 | 0.900 | 0.115 | 0.512 |
| `fixed_800_120` | 102 | 772.0 | 0.900 | 0.850 | 0.125 | 0.783 |
| `fixed_1400_200` | 58 | 1335.1 | 1.000 | 0.933 | 0.174 | 0.964 |
| `type_aware_800_120` | 146 | 615.9 | 0.900 | 0.850 | **0.788** | **0.926** |

**Why `type_aware_800_120` (with 5-row table chunks) was selected:**
- `fixed_400_50` fragments tables badly (`table_header_retention = 0.512`, meaning almost half of table chunks lack column names) and splits 88.5% of clause chunks mid-clause.
- `fixed_1400_200` achieves high recall only by packing ~1,335 chars (often whole single-page documents or dozens of unrelated HS rows) into each vector, while still breaking 82.6% of clause boundaries (`0.174`).
- `type_aware_800_120` keeps `Recall@3 = 0.900` at compact `615.9`-char chunks while raising **clause boundary integrity 6.3× (`0.125 → 0.788`)** and **table header retention (`0.783 → 0.926`)**.
- *Observed limitation*: Exact 8-digit tariff lookups (e.g., `03061910`) inside multi-page schedules still benefit from adding BM25 keyword fusion alongside dense embeddings in the next retrieval phase.

## 4. Metadata Schema, Deterministic IDs & Version Superseding

Every chunk stored in ChromaDB (`harbourlight_archive`, cosine HNSW, `all-MiniLM-L6-v2`, 384-dim) carries:
- `document_id`: `doc_<sha256[:12]>`
- `series_id`: Logical policy family (e.g. `series_rodtep_rates`, `series_halal_certification`)
- `type`: `tabular_schedule` | `clause_document` | `circular` | `scanned_notice` | `bilingual_notice`
- `title`: Extracted normalized Subject header
- `date`: ISO-8601 (`YYYY-MM-DD`) parsed from `Dated:` header
- `page_range`: Page or span (`"1"` or `"2-3"`)
- `language`: `"en"`, `"hi"`, or `"en+hi"`
- `version`: Chronological integer (`1, 2, 3, ...`) within `series_id`
- `status`: `"active"` or `"superseded"`
- `superseded_by`: `document_id` of the latest active circular (empty when active)

**Deterministic Chunk ID (`make_chunk_id`):**
`{document_id}_v{version}_c{chunk_index:04d}_{sha256(document_id|version|chunk_index|text)[:10]}`

Because IDs are deterministic and `upsert_chunks()` checks existing IDs before embedding, rerunning `pipeline.py` skips all existing chunks (`chunks_added = 0`, `chunks_skipped_existing = 535`, `chunks_marked_superseded = 0`), while exact byte duplicates in `Data/` are deduplicated by `file_hash`.

**Version Superseding (`scripts/run_demo.py` / `outputs/version_update_demo.json`):**
When a newer circular in a `series_id` arrives via `ingest_single_pdf()`, `supersede_older_versions()` updates all prior chunks in ChromaDB to `status="superseded"` and `superseded_by=<new_doc_id>`, while `search_chunks(..., active_only=True)` filters to `status == "active"`:
- **RoDTEP Rates (`series_rodtep_rates`)**: `Notification_60.pdf` (v1) → `CORRIGENDUM_Notification_60.pdf` (v2, supersedes 2) → `Notification_66.pdf` (v3, supersedes 4; active = 4).
- **Halal Certification (`series_halal_certification`)**: `Notification_No_23_04_20241_0.pdf` (v1) → `Notification_59.pdf` (v2, supersedes 2) → `28_2026_27_Notification.pdf` (v3, supersedes 7) → `Notification_48_2026_27.pdf` (v4, supersedes 10; active = 3).
