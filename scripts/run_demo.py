"""Demonstrate Task 5 (circular version updates) and filtered vector retrieval."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_rag_mini_project.config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR, OUTPUT_DIR
from llm_rag_mini_project.pipeline import ingest_single_pdf
from llm_rag_mini_project.vectordb.vector_store import get_collection, get_embedder, search_chunks


def demonstrate_version_updates() -> list[dict]:
    """Show incremental circular updates marking older chunks as superseded on 2 series."""
    embedder = get_embedder()
    with tempfile.TemporaryDirectory() as td:
        collection = get_collection(chroma_dir=Path(td), name="updates_demo", reset=True)
        return _run_update_examples(collection, embedder)


def _run_update_examples(collection, embedder) -> list[dict]:

    examples = [
        {
            "series": "RoDTEP Rates Policy",
            "query": "Are RoDTEP rates reduced to 50 percent or restored?",
            "files": [
                "Notification_60.pdf",
                "CORRIGENDUM_Notification_60.pdf",
                "Notification_66.pdf",
            ],
        },
        {
            "series": "Halal Certification Streamlining",
            "query": "Streamlining of Halal certification process for meat and meat products",
            "files": [
                "Notification_No_23_04_20241_0.pdf",
                "Notification_59.pdf",
                "28_2026_27_Notification.pdf",
                "Notification_48_2026_27.pdf",
            ],
        },
    ]

    summaries = []
    for ex in examples:
        steps = []
        for fname in ex["files"]:
            res = ingest_single_pdf(DATA_DIR / fname, collection, embedder)
            steps.append(res)

        all_series = collection.get(
            where={"series_id": steps[0]["series_id"]}, include=["metadatas"]
        )["metadatas"]
        active_cnt = sum(1 for m in all_series if m["status"] == "active")
        superseded_cnt = sum(1 for m in all_series if m["status"] == "superseded")
        hits = search_chunks(collection, ex["query"], embedder, n_results=2, active_only=True)

        summary = {
            "example": ex["series"],
            "ingestion_steps": steps,
            "active_chunks": active_cnt,
            "superseded_chunks": superseded_cnt,
            "top_active_hit": {
                "file_name": hits[0]["metadata"]["file_name"],
                "version": hits[0]["metadata"]["version"],
                "status": hits[0]["metadata"]["status"],
                "score": hits[0]["score"],
            },
        }
        summaries.append(summary)

    (OUTPUT_DIR / "version_update_demo.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    return summaries


def run_sample_queries():
    """Run sample filtered searches against the main populated vector collection."""
    collection = get_collection(chroma_dir=CHROMA_DIR, name=COLLECTION_NAME, reset=False)
    embedder = get_embedder()

    queries = [
        ("What is the latest RoDTEP rate policy?", {"active_only": True}),
        ("Tariff item 03061910 Krill RoDTEP rate and cap", {"active_only": True, "doc_type": "tabular_schedule"}),
        ("Previous superseded Halal certification notification", {"active_only": False}),
    ]
    for q, opts in queries:
        print(f"\nQuery: {q} | filters={opts}")
        for h in search_chunks(collection, q, embedder, n_results=2, **opts):
            m = h["metadata"]
            print(
                f"  score={h['score']} | {m['file_name']} (v{m['version']}, {m['status']}, "
                f"type={m['type']}, p.{m['page_range']})"
            )
            print(f"    {h['text'][:160].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    print("=== Version Update Demo (2 Real Circular Series) ===")
    print(json.dumps(demonstrate_version_updates(), indent=2))
    print("\n=== Sample Searches on Populated Archive ===")
    run_sample_queries()
