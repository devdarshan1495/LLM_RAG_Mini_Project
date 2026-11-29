"""Configuration for the Harbourlight Shipping Agency PDF ingestion pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
CHROMA_DIR = BASE_DIR / "chroma_db"
OUTPUT_DIR = BASE_DIR / "outputs"

COLLECTION_NAME = "harbourlight_archive"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Parsing & OCR thresholds
MIN_TEXT_CHARS_PER_PAGE = 40
OCR_DPI = 200
OCR_LANG = "eng"  # Change to "eng+hin" when ingesting mixed English/Hindi PDFs

# Type-aware chunking parameters (justified by experiment.py)
CHUNKING_CONFIG = {
    "circular": {"strategy": "fixed_window", "chunk_size": 800, "overlap": 120},
    "scanned_notice": {"strategy": "fixed_window", "chunk_size": 800, "overlap": 120},
    "clause_document": {"strategy": "clause_aware", "max_chars": 1100, "overlap": 100},
    "tabular_schedule": {"strategy": "row_aware", "rows_per_chunk": 5, "max_chars": 900},
    "bilingual_notice": {"strategy": "sentence_aware", "chunk_size": 800, "overlap": 120},
}
