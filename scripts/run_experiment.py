"""Small retrieval & boundary-integrity experiment to justify chunk size and overlap."""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_rag_mini_project.chunking.chunker import (
    chunk_clause_aware,
    chunk_fixed_window,
    chunk_table_row_aware,
)
from llm_rag_mini_project.config import DATA_DIR, OUTPUT_DIR
from llm_rag_mini_project.ingestion.metadata import build_document_metadata
from llm_rag_mini_project.ingestion.parser import parse_pdf
from llm_rag_mini_project.vectordb.vector_store import get_embedder

# Curated evaluation queries grounded in real PDFs across Data/
EVAL_QUERIES = [
    {
        "query": "RoDTEP rates reduced to 50% of existing rates and value caps",
        "expected_file": "Notification_60.pdf",
        "expected_terms": ["50%", "rodtep"],
    },
    {
        "query": "RoDTEP Chapter 01 to 24 exempted from reduced rates corrigendum",
        "expected_file": "CORRIGENDUM_Notification_60.pdf",
        "expected_terms": ["chapter 01", "24"],
    },
    {
        "query": "Tariff item 03061910 Krill RoDTEP rate percentage FOB cap",
        "expected_file": "Notification_15.pdf",
        "expected_terms": ["03061910", "krill"],
    },
    {
        "query": "Urad beans free import policy extended up to 31.03.2027",
        "expected_file": "Notification_71.pdf",
        "expected_terms": ["07133110", "urad"],
    },
    {
        "query": "RELIEF component I export credit support ECGC Strait of Hormuz",
        "expected_file": "Notification_65.pdf",
        "expected_terms": ["ecgc", "hormuz"],
    },
    {
        "query": "Inventory-based cross-border e-commerce export framework FTP 2023",
        "expected_file": "27_2026_27_Notification.pdf",
        "expected_terms": ["e-commerce", "inventory"],
    },
    {
        "query": "Groundnut export to Russian Federation pre-shipment quality certification APEDA",
        "expected_file": "Notification No. 28\xa0 (RE – 2012)_2009-2014 New Delhi, Dated _\xa0\xa0 3rd January, 2013.pdf",
        "expected_terms": ["groundnut", "russian"],
    },
    {
        "query": "Approved Exporter Scheme self-certification Certificate of Origin Para 2.62",
        "expected_file": "Notification_05 (1).pdf",
        "expected_terms": ["approved exporter", "2.62"],
    },
    {
        "query": "Urad and tur import MoU Myanmar Malawi Mozambique pigeon peas",
        "expected_file": "PNEng1702.pdf",
        "expected_terms": ["myanmar", "malawi"],
    },
    {
        "query": "Free import policy of Tur pigeon peas extended",
        "expected_file": "Notification_72.pdf",
        "expected_terms": ["tur", "pigeon"],
    },
]

CONFIGS = [
    {"name": "fixed_400_50", "mode": "fixed", "chunk_size": 400, "overlap": 50},
    {"name": "fixed_800_120", "mode": "fixed", "chunk_size": 800, "overlap": 120},
    {"name": "fixed_1400_200", "mode": "fixed", "chunk_size": 1400, "overlap": 200},
    {"name": "type_aware_800_120", "mode": "type_aware", "chunk_size": 800, "overlap": 120},
]


def _cosine_top_k(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int = 5) -> list[int]:
    scores = doc_vecs @ query_vec
    return list(np.argsort(-scores)[:k])


def _build_chunks(parsed_docs: list[dict], metas: list[dict], cfg: dict) -> tuple[list[dict], float, float]:
    chunks = []
    clause_starts = 0
    clause_chunks = 0
    tbl_with_hdr = 0
    tbl_chunks = 0

    for parsed, meta in zip(parsed_docs, metas):
        pages = parsed["pages"]
        if cfg["mode"] == "fixed":
            merged_pages = []
            for p in pages:
                tbl_txt = "\n".join(" | ".join(r) for t in p["tables"] for r in t)
                combined = "\n".join(x for x in (p["text"], tbl_txt) if x)
                merged_pages.append({"page_num": p["page_num"], "text": combined})
            raw = chunk_fixed_window(merged_pages, chunk_size=cfg["chunk_size"], overlap=cfg["overlap"])
        else:
            if meta["type"] == "clause_document":
                raw = chunk_clause_aware(pages, max_chars=1100, overlap=100)
            else:
                raw = chunk_fixed_window(pages, chunk_size=cfg["chunk_size"], overlap=cfg["overlap"])
            for p in pages:
                for tbl in p["tables"]:
                    raw.extend(chunk_table_row_aware(tbl, p["page_num"], rows_per_chunk=5, max_chars=900))

        if meta["type"] == "clause_document":
            for c in raw:
                if c["kind"] != "table":
                    clause_chunks += 1
                    first = c["text"].splitlines()[0].strip()
                    if re.match(
                        r"^(?:(?:\d+(?:\.\d+)+|\d+\.)\s|\(\s*[a-z0-9]{1,3}\s*\)\s|[ivxlcdm]{1,4}\.\s|[a-z]\.\s|Para\s+\d+|Subject|Annexure|\[?To be|\(To be|Government|S\.O\.)",
                        first,
                        re.I,
                    ):
                        clause_starts += 1

        if meta["type"] == "tabular_schedule":
            for c in raw:
                if c["kind"] == "table" or "|" in c["text"]:
                    tbl_chunks += 1
                    low = c["text"].lower()
                    if any(h in low for h in ("tariff item", "hs code", "itc (hs)", "para", "existing para", "description")):
                        tbl_with_hdr += 1

        for c in raw:
            chunks.append({"file_name": parsed["file_name"], "text": c["text"]})

    clause_integrity = round(clause_starts / max(1, clause_chunks), 3)
    table_hdr_retention = round(tbl_with_hdr / max(1, tbl_chunks), 3)
    return chunks, clause_integrity, table_hdr_retention


def _embed_normalized(embedder, texts: list[str]) -> np.ndarray:
    """Embed texts and L2-normalize vectors so dot product equals cosine similarity."""
    vecs = np.array([list(map(float, v)) for v in embedder(texts)], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def _evaluate_retrieval(q_vecs: np.ndarray, chunk_vecs: np.ndarray, chunks: list[dict]) -> tuple[float, float]:
    """Compute Recall@3 and MRR@5 over EVAL_QUERIES."""
    recall_at_3 = 0
    mrr_sum = 0.0
    for qi, q in enumerate(EVAL_QUERIES):
        top5 = _cosine_top_k(q_vecs[qi], chunk_vecs, k=5)
        rank = None
        for r_idx, ci in enumerate(top5, start=1):
            hit = chunks[ci]
            if hit["file_name"] == q["expected_file"] and any(t in hit["text"].lower() for t in q["expected_terms"]):
                rank = r_idx
                break
        if rank is not None:
            mrr_sum += 1.0 / rank
            if rank <= 3:
                recall_at_3 += 1
    total = len(EVAL_QUERIES)
    return round(recall_at_3 / total, 3), round(mrr_sum / total, 3)


def run_experiment() -> list[dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_files = sorted({q["expected_file"] for q in EVAL_QUERIES})
    parsed_docs = [parse_pdf(DATA_DIR / fname) for fname in eval_files]
    metas = [build_document_metadata(d) for d in parsed_docs]
    embedder = get_embedder()

    q_vecs = _embed_normalized(embedder, [q["query"] for q in EVAL_QUERIES])

    results = []
    for cfg in CONFIGS:
        chunks, clause_integrity, table_hdr_retention = _build_chunks(parsed_docs, metas, cfg)
        chunk_vecs = _embed_normalized(embedder, [c["text"] for c in chunks])
        recall_at_3, mrr_at_5 = _evaluate_retrieval(q_vecs, chunk_vecs, chunks)

        row = {
            "config": cfg["name"],
            "num_chunks": len(chunks),
            "avg_chunk_chars": round(sum(len(c["text"]) for c in chunks) / len(chunks), 1),
            "recall_at_3": recall_at_3,
            "mrr_at_5": mrr_at_5,
            "clause_boundary_integrity": clause_integrity,
            "table_header_retention": table_hdr_retention,
        }
        results.append(row)
        print(row)

    out_path = OUTPUT_DIR / "chunking_experiment.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_experiment()
