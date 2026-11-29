"""Stage 4: End-to-end repeatable PDF ingestion pipeline and report generator."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from llm_rag_mini_project.chunking.chunker import chunk_document
from llm_rag_mini_project.config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR, OUTPUT_DIR
from llm_rag_mini_project.ingestion.metadata import build_document_metadata, resolve_series_versions
from llm_rag_mini_project.ingestion.parser import file_sha256, parse_pdf
from llm_rag_mini_project.vectordb.vector_store import (
    export_collection_jsonl,
    get_collection,
    get_embedder,
    supersede_older_versions,
    upsert_chunks,
)


def run_ingestion(
    data_dir: Path = DATA_DIR,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    report_path: Path | None = None,
    reset: bool = False,
) -> dict:
    """Parse PDFs, chunk by structure, resolve versions, embed, and upsert into ChromaDB."""
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(data_dir.glob("*.pdf"))
    collection = get_collection(chroma_dir=chroma_dir, name=collection_name, reset=reset)
    count_before = collection.count()
    embedder = get_embedder()

    seen_hashes: dict[str, str] = {}
    parsed_docs: list[dict] = []
    duplicate_files: list[str] = []
    failures: list[dict] = []

    for pdf_path in pdf_files:
        try:
            fhash = file_sha256(pdf_path)
            if fhash in seen_hashes:
                duplicate_files.append(pdf_path.name)
                continue
            seen_hashes[fhash] = pdf_path.name
            parsed_docs.append(parse_pdf(pdf_path))
        except Exception as exc:
            failures.append({"file_name": pdf_path.name, "error": str(exc)})

    doc_metas = [build_document_metadata(d) for d in parsed_docs]
    resolve_series_versions(doc_metas)

    # Reconcile in-memory versions with any prior versions already in ChromaDB
    # so that files removed from Data/ between runs get their chunks superseded.
    checked_series: set[str] = set()
    for meta in doc_metas:
        sid = meta["series_id"]
        if sid.startswith("doc_") or sid in checked_series:
            continue
        checked_series.add(sid)
        existing = collection.get(where={"series_id": sid}, include=["metadatas"])
        if not existing["metadatas"]:
            continue
        db_hashes = {m.get("file_hash") for m in existing["metadatas"]}
        batch_hashes = {m["file_hash"] for m in doc_metas if m["series_id"] == sid}
        if db_hashes - batch_hashes:  # DB has docs NOT in the current batch
            max_db_ver = max(m.get("version", 1) for m in existing["metadatas"])
            series_metas = sorted(
                [m for m in doc_metas if m["series_id"] == sid],
                key=lambda m: (m["date"], m["file_name"]),
            )
            for offset, m in enumerate(series_metas):
                m["version"] = max_db_ver + 1 + offset
            latest = series_metas[-1]
            for m in series_metas[:-1]:
                m["status"] = "superseded"
                m["superseded_by"] = latest["document_id"]
            latest["status"] = "active"
            latest["superseded_by"] = ""

    all_chunks: list[dict] = []
    superseded_count = 0
    for parsed, meta in zip(parsed_docs, doc_metas):
        doc_chunks = chunk_document(parsed, meta)
        all_chunks.extend(doc_chunks)
        if meta["status"] == "active" and meta["version"] > 1:
            superseded_count += supersede_older_versions(
                collection, meta["series_id"], meta["version"], meta["document_id"]
            )

    upsert_stats = upsert_chunks(collection, all_chunks, embedder)
    count_after = collection.count()

    export_path = OUTPUT_DIR / "vector_export.jsonl"
    export_collection_jsonl(collection, export_path)

    report = {
        "files_found": len(pdf_files),
        "files_processed": len(pdf_files),
        "unique_documents": len(parsed_docs),
        "duplicate_files_skipped": len(duplicate_files),
        "duplicate_file_names": duplicate_files,
        "pages_parsed": sum(d["page_count"] for d in parsed_docs),
        "ocr_pages": sum(d["ocr_pages"] for d in parsed_docs),
        "tables_extracted": sum(len(p["tables"]) for d in parsed_docs for p in d["pages"]),
        "chunks_created": len(all_chunks),
        "chunks_added": upsert_stats["added"],
        "chunks_skipped_existing": upsert_stats["skipped"],
        "chunks_marked_superseded": superseded_count,
        "collection_count_before": count_before,
        "collection_count_after": count_after,
        "failures": len(failures),
        "failure_details": failures,
        "documents_by_type": dict(Counter(m["type"] for m in doc_metas)),
        "chunks_by_type": dict(Counter(c["metadata"]["type"] for c in all_chunks)),
        "documents_by_language": dict(Counter(m["language"] for m in doc_metas)),
        "time_taken_seconds": round(time.perf_counter() - t0, 2),
    }

    target_report = report_path or (OUTPUT_DIR / "ingestion_report.json")
    target_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def ingest_single_pdf(pdf_path: Path, collection, embedder, series_id_override: str | None = None) -> dict:
    """Incrementally ingest one PDF, marking any earlier version in its series as superseded."""
    parsed = parse_pdf(pdf_path)
    meta = build_document_metadata(parsed)
    if series_id_override:
        meta["series_id"] = series_id_override

    existing = collection.get(where={"series_id": meta["series_id"]}, include=["metadatas"])
    other_versions = [
        m.get("version", 1)
        for m in existing["metadatas"]
        if m.get("file_hash") != meta["file_hash"]
    ]
    if other_versions:
        meta["version"] = max(other_versions) + 1

    superseded = supersede_older_versions(
        collection, meta["series_id"], meta["version"], meta["document_id"]
    )
    chunks = chunk_document(parsed, meta)
    upsert_stats = upsert_chunks(collection, chunks, embedder)
    return {
        "file_name": meta["file_name"],
        "document_id": meta["document_id"],
        "series_id": meta["series_id"],
        "version": meta["version"],
        "chunks_added": upsert_stats["added"],
        "chunks_marked_superseded": superseded,
    }


def main():
    parser = argparse.ArgumentParser(description="Harbourlight Shipping PDF ingestion pipeline.")
    parser.add_argument("--reset", action="store_true", help="Reset vector collection before ingesting.")
    parser.add_argument("--report", type=Path, default=None, help="Output path for ingestion report JSON.")
    args = parser.parse_args()

    report = run_ingestion(reset=args.reset, report_path=args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
