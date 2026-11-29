# LLM RAG Mini Project

Parser stage for the Harbourlight PDF archive, managed with [uv](https://docs.astral.sh/uv/).

## Layout

```text
pyproject.toml                         # project metadata + dependencies + CLI entry point
uv.lock                                # pinned dependency versions
src/llm_rag_mini_project/
    __init__.py
    ingest_parser.py                   # parsing script (Task 1)
Data/                                  # source PDFs
```

## Setup

The Python side is fully handled by uv:

```bash
uv sync
```

Tesseract (the OCR engine) is a system binary and must be installed separately.
The documents are English-only, so no extra language packs are needed:

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt install tesseract-ocr tesseract-ocr-eng
```

Check it with:

```bash
tesseract --list-langs
```

## Run

No arguments and no setup of directories: paths are resolved relative to the
project root, so the stage can be launched from any working directory.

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

Outputs in `parsed_out/`: `pages.jsonl`, `tables.jsonl`, `manifest.csv`,
`report.json`, `docs/*.json` (cache) and `tables/*.csv`.
Re-running skips PDFs already present in the cache.
