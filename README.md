# LLM RAG Mini Project — Harbourlight Shipping Agency Document Archive

End-to-end repeatable PDF ingestion pipeline and parser stage for the Harbourlight PDF archive (`Data/`), covering parsing (born-digital text, tables, and OCR fallback), type-aware chunking, versioned metadata with deterministic IDs, and persistent ChromaDB vector indexing.

## Layout

```text
pyproject.toml                         # project metadata + dependencies + CLI entry point
uv.lock                                # pinned dependency versions
requirements.txt                       # pipeline dependencies
src/llm_rag_mini_project/              # standalone parser package
    __init__.py
    ingest_parser.py                   # Task 1 Tesseract + OpenCV parser CLI
config.py                              # paths, OCR thresholds, embedding model, chunking settings
ocr_helper.swift                       # macOS Vision OCR helper (en-US + hi-IN)
parser.py                              # PDF parser (PyMuPDF + pdfplumber tables + Vision/Tesseract OCR)
metadata.py                            # title, ISO date, language, doc type, and version series resolver
chunker.py                             # row-aware table, clause-aware, fixed-window, and bilingual chunkers
vector_store.py                        # ONNX MiniLM-L6-v2 embedder, ChromaDB upsert, superseding, search
ingest.py                              # end-to-end ingestion pipeline + duplicate detection + JSON report
experiment.py                          # chunk-size & overlap experiment (outputs/chunking_experiment.json)
demo.py                                # circular version superseding & filtered query demonstration
tests_check.py                         # runnable assert-based self-checks
DESIGN_NOTE.md                         # architecture, experiment results, and metadata schema
Data/                                  # source PDFs (52 files)
```

## Setup

Using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
# or install pipeline dependencies into .venv
uv pip install -r requirements.txt
```

### OCR Engine

- On **macOS**, `parser.py` uses Apple's native Vision framework via `ocr_helper.swift` (supports `en-US` and `hi-IN`) with zero extra installs.
- On **Linux / Debian** or when using `ingest_parser.py` (`Tesseract`), install Tesseract separately:

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt install tesseract-ocr tesseract-ocr-eng
```

Check installed languages with:

```bash
tesseract --list-langs
```

## Run

### Option A: End-to-End Ingestion & Vector Index Pipeline (Tasks 1–6)

```bash
# Run unit self-checks
.venv/bin/python tests_check.py

# Run 1: fresh full ingestion (populates chroma_db/ and outputs/vector_export.jsonl)
.venv/bin/python ingest.py --reset --report outputs/ingestion_report_run1.json

# Run 2: rerun without --reset to verify idempotency (chunks_added == 0)
.venv/bin/python ingest.py --report outputs/ingestion_report_run2.json

# Run chunking experiment and version update + query demo
.venv/bin/python experiment.py
.venv/bin/python demo.py
```

### Option B: Standalone Parser Stage (`ingest_parser.py` via `uv`)

No arguments and no setup of directories: paths are resolved relative to the project root, so the stage can be launched from any working directory.

```bash
uv run ingest-parser
# or
uv run python -m llm_rag_mini_project.ingest_parser
```

Defaults (defined as constants at the top of `ingest_parser.py`):

| Setting | Value | Meaning |
| --- | --- | --- |
| `INPUT_DIR` | `<project>/Data` | source PDFs |
| `OUTPUT_DIR` | `<project>/parsed_out` | created automatically, always used |
| `PROCESS_ALL` | `True` | whole archive, no sampling |
| `LANG` | `eng` | English OCR |
| `WORKERS` | CPU count - 1 | parallel parsing |
| `FORCE` | `False` | reuse cached documents |

Outputs in `parsed_out/`: `pages.jsonl`, `tables.jsonl`, `manifest.csv`, `report.json`, `docs/*.json` (cache), and `tables/*.csv`. Re-running skips PDFs already present in the cache.
