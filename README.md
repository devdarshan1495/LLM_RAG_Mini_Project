# LLM RAG Mini Project — Harbourlight Shipping Agency Document Archive

End-to-end repeatable PDF ingestion pipeline and parser stage for the Harbourlight PDF archive (`Data/`), organized in a clean GenAI/RAG package layout (`src/`, `scripts/`, `tests/`, `docs/`, `outputs/`).

## Layout

```text
pyproject.toml                         # project metadata, dependencies & CLI entry points
uv.lock                                # pinned dependency versions
requirements.txt                       # pipeline dependencies
.gitignore                             # ignores .venv/, __pycache__/, .DS_Store, parsed_out/*
README.md
Data/                                  # source PDFs (52 files)
chroma_db/                             # persistent ChromaDB vector index
docs/
    DESIGN_NOTE.md                     # architecture, experiment results & metadata schema
outputs/                               # ingestion reports, experiment metrics, vector export
scripts/
    run_experiment.py                  # chunk size & overlap evaluation (Task 2)
    run_demo.py                        # circular version updates & filtered queries (Task 5)
src/llm_rag_mini_project/
    __init__.py
    config.py                          # paths, OCR thresholds, embedding model, chunking settings
    pipeline.py                        # end-to-end ingestion CLI (`ingest-archive`)
    ingestion/
        __init__.py
        ocr_helper.swift               # native macOS Vision OCR helper (en-US + hi-IN)
        parser.py                      # PyMuPDF + pdfplumber tables + Vision/Tesseract OCR
        metadata.py                    # title, ISO date, language, doc type & version series
        ingest_parser.py               # standalone Task 1 Tesseract + OpenCV parser (`ingest-parser`)
    chunking/
        __init__.py
        chunker.py                     # row-aware, clause-aware, fixed-window & bilingual chunkers
    vectordb/
        __init__.py
        vector_store.py                # ONNX MiniLM-L6-v2 embedder, upsert, superseding, search
tests/
    test_pipeline.py                   # fast assert-based self-checks
```

## Setup

Using [uv](https://docs.astral.sh/uv/):

```bash
uv pip install -e . --no-deps          # install local package cleanly into existing .venv
# or for full uv environment setup:
uv sync
```

### OCR Engine

- On **macOS**, `parser.py` uses Apple's native Vision framework via `src/llm_rag_mini_project/ingestion/ocr_helper.swift` (supports `en-US` and `hi-IN`) with zero extra installs.
- On **Linux / Debian** or when running `ingest_parser.py` (`Tesseract`), install Tesseract separately:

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
.venv/bin/python tests/test_pipeline.py

# Run 1: fresh full ingestion (populates chroma_db/ and outputs/vector_export.jsonl)
.venv/bin/python -m llm_rag_mini_project.pipeline --reset --report outputs/ingestion_report_run1.json

# Run 2: rerun without --reset to verify idempotency (chunks_added == 0)
.venv/bin/python -m llm_rag_mini_project.pipeline --report outputs/ingestion_report_run2.json

# Run chunking experiment and version update + query demo
.venv/bin/python scripts/run_experiment.py
.venv/bin/python scripts/run_demo.py
```

### Option B: Standalone Parser Stage (`ingest_parser.py` via `uv`)

```bash
uv run ingest-parser
# or
uv run python -m llm_rag_mini_project.ingestion.ingest_parser
```

Defaults (defined as constants at the top of `src/llm_rag_mini_project/ingestion/ingest_parser.py`):

| Setting | Value | Meaning |
| --- | --- | --- |
| `INPUT_DIR` | `<project>/Data` | source PDFs |
| `OUTPUT_DIR` | `<project>/parsed_out` | created automatically, always used |
| `PROCESS_ALL` | `True` | whole archive, no sampling |
| `LANG` | `eng` | English OCR |
| `WORKERS` | CPU count - 1 | parallel parsing |
| `FORCE` | `False` | reuse cached documents |

Outputs in `parsed_out/`: `pages.jsonl`, `tables.jsonl`, `manifest.csv`, `report.json`, `docs/*.json` (cache), and `tables/*.csv`. Re-running skips PDFs already present in the cache.
