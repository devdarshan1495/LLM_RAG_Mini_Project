# LLM RAG Mini Project — Harbourlight Shipping Agency Document Archive

End-to-end repeatable PDF ingestion pipeline and parser stage for the Harbourlight PDF archive (`Data/`), organized in a clean GenAI/RAG package layout (`src/`, `scripts/`, `tests/`, `docs/`, `outputs/`).

## Layout

```text
pyproject.toml                         # project metadata, dependencies & CLI entry points
uv.lock                                # pinned dependency versions
requirements.txt                       # pipeline dependencies
.gitignore                             # ignores .venv/, __pycache__/, .DS_Store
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
        parser.py                      # PyMuPDF + pdfplumber tables + Tesseract OCR + stamp removal + deskew
        metadata.py                    # title, ISO date, language, doc type & version series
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

### OCR Engine (Tesseract)

`parser.py` uses **Tesseract** (`--oem 1`, English by default via `OCR_LANG = "eng"`, or `"eng+hin"` for mixed English/Hindi PDFs):

```bash
# macOS
brew install tesseract
# (optional for Hindi OCR)
brew install tesseract-lang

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
uv run python tests/test_pipeline.py
# or: python3 tests/test_pipeline.py  (with package installed via pip install -e .)

# Run 1: fresh full ingestion (populates chroma_db/ and outputs/vector_export.jsonl)
uv run python -m llm_rag_mini_project.pipeline --reset --report outputs/ingestion_report_run1.json

# Run 2: rerun without --reset to verify idempotency (chunks_added == 0)
uv run python -m llm_rag_mini_project.pipeline --report outputs/ingestion_report_run2.json

# Run chunking experiment and version update + query demo
uv run python scripts/run_experiment.py
uv run python scripts/run_demo.py
```


