"""Runnable assert-based self-checks for parser, metadata, chunking, and vector store idempotency."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_rag_mini_project.chunking.chunker import (
    chunk_clause_aware,
    chunk_sentence_aware,
    chunk_table_row_aware,
    make_chunk_id,
)
from llm_rag_mini_project.ingestion.metadata import detect_language
from llm_rag_mini_project.vectordb.vector_store import (
    get_collection,
    get_embedder,
    search_chunks,
    supersede_older_versions,
    upsert_chunks,
)


def test_deterministic_ids():
    c1 = make_chunk_id("doc_abc", 1, 0, "RoDTEP rates rationalised to 50%")
    c2 = make_chunk_id("doc_abc", 1, 0, "RoDTEP rates rationalised to 50%")
    c3 = make_chunk_id("doc_abc", 2, 0, "RoDTEP rates rationalised to 50%")
    assert c1 == c2, "Same inputs must produce identical chunk_id"
    assert c1 != c3, "Version change must produce distinct chunk_id"


def test_clause_and_table_chunking():
    pages = [
        {
            "page_num": 1,
            "text": (
                "1. First charter clause covering laytime and demurrage calculations.\n"
                "2. Second charter clause covering vessel seaworthiness and certificates.\n"
                "3. Third charter clause covering force majeure and port congestion."
            ),
        }
    ]
    cls_chunks = chunk_clause_aware(pages, max_chars=95, overlap=20)
    assert len(cls_chunks) >= 2
    for ch in cls_chunks:
        first_char = ch["text"].lstrip()[0]
        assert first_char in {"1", "2", "3"}, f"Split mid-clause: {ch['text']}"

    table = [
        ["ITC Code", "Commodity", "Policy"],
        ["03061910", "Krill", "Free"],
        ["07133110", "Urad", "Free"],
        ["10063090", "Non-Basmati Rice", "Restricted"],
        ["17011400", "Raw Sugar", "Free"],
    ]
    tbl_chunks = chunk_table_row_aware(table, page_num=2, rows_per_chunk=2, max_chars=500)
    assert len(tbl_chunks) == 2
    for ch in tbl_chunks:
        assert "ITC Code | Commodity | Policy" in ch["text"], "Header must repeat in every table chunk"


def test_bilingual_english_hindi():
    mixed = (
        "Customs Notice No. 12: All cargo manifests must be filed electronically. "
        "सभी आयातकों को सूचित किया जाता है कि दस्तावेज़ समय पर जमा करें। "
        "Late filings attract penalty."
    )
    assert detect_language(mixed) == "en+hi"
    assert detect_language("Pure English circular") == "en"
    assert detect_language("केवल हिंदी सूचना।") == "hi"

    chunks = chunk_sentence_aware([{"page_num": 1, "text": mixed}], chunk_size=120, overlap=20)
    assert len(chunks) >= 2
    assert any("सभी आयातकों" in c["text"] for c in chunks)


def test_idempotent_upsert_and_superseding():
    embedder = get_embedder()
    with tempfile.TemporaryDirectory() as td:
        col = get_collection(chroma_dir=Path(td), name="test_col", reset=True)
        v1_chunk = {
            "id": make_chunk_id("doc_v1", 1, 0, "RoDTEP rates cut by 50 percent"),
            "text": "RoDTEP rates cut by 50 percent",
            "metadata": {
                "document_id": "doc_v1",
                "series_id": "series_test",
                "file_name": "v1.pdf",
                "file_hash": "aaa",
                "type": "circular",
                "chunk_kind": "prose",
                "strategy": "fixed_window",
                "title": "RoDTEP rates",
                "date": "2026-02-23",
                "page_range": "1",
                "language": "en",
                "version": 1,
                "status": "active",
                "superseded_by": "",
            },
        }
        r1 = upsert_chunks(col, [v1_chunk], embedder)
        assert r1["added"] == 1 and col.count() == 1

        # Second upsert of identical chunk must add nothing
        r2 = upsert_chunks(col, [v1_chunk], embedder)
        assert r2["added"] == 0 and r2["skipped"] == 1 and col.count() == 1

        # Supersede v1 with v2
        marked = supersede_older_versions(col, "series_test", 2, "doc_v2")
        assert marked == 1
        v2_chunk = {
            "id": make_chunk_id("doc_v2", 2, 0, "RoDTEP rates restored to 100 percent"),
            "text": "RoDTEP rates restored to 100 percent",
            "metadata": {
                **v1_chunk["metadata"],
                "document_id": "doc_v2",
                "file_name": "v2.pdf",
                "file_hash": "bbb",
                "date": "2026-03-23",
                "version": 2,
                "status": "active",
                "superseded_by": "",
            },
        }
        upsert_chunks(col, [v2_chunk], embedder)
        hits = search_chunks(col, "RoDTEP rates", embedder, n_results=5, active_only=True)
        assert len(hits) == 1 and hits[0]["metadata"]["document_id"] == "doc_v2"


if __name__ == "__main__":
    test_deterministic_ids()
    test_clause_and_table_chunking()
    test_bilingual_english_hindi()
    test_idempotent_upsert_and_superseding()
    print("All self-checks passed!")
