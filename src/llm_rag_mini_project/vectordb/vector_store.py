"""Stage 3: Local embedding and persistent ChromaDB vector store operations."""

import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from llm_rag_mini_project.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME


def get_embedder() -> ONNXMiniLM_L6_V2:
    """Return local ONNX MiniLM-L6-v2 embedder (384 dimensions)."""
    return ONNXMiniLM_L6_V2()


def get_collection(chroma_dir: Path = CHROMA_DIR, name: str = COLLECTION_NAME, reset: bool = False):
    """Open or create the persistent ChromaDB collection."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        try:
            client.delete_collection(name=name)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL_NAME},
    )


def supersede_older_versions(collection, series_id: str, current_version: int, current_doc_id: str) -> int:
    """Mark chunks of older versions in the same circular series as superseded."""
    if current_version <= 1:
        return 0

    existing = collection.get(
        where={"$and": [{"series_id": series_id}, {"version": {"$lt": current_version}}]},
        include=["metadatas"],
    )
    if not existing["ids"]:
        return 0

    ids_to_update, metas_to_update = [], []
    for cid, meta in zip(existing["ids"], existing["metadatas"]):
        if meta.get("status") != "superseded" or meta.get("superseded_by") != current_doc_id:
            updated = dict(meta)
            updated["status"] = "superseded"
            updated["superseded_by"] = current_doc_id
            ids_to_update.append(cid)
            metas_to_update.append(updated)

    if ids_to_update:
        collection.update(ids=ids_to_update, metadatas=metas_to_update)
    return len(ids_to_update)


def upsert_chunks(collection, chunks: list[dict], embedder, batch_size: int = 64) -> dict:
    """Embed and upsert only new chunks; skip existing deterministic IDs (idempotent)."""
    existing_ids = set(collection.get(include=[])["ids"])
    to_add = [c for c in chunks if c["id"] not in existing_ids]
    skipped = len(chunks) - len(to_add)

    for i in range(0, len(to_add), batch_size):
        batch = to_add[i : i + batch_size]
        texts = [c["text"] for c in batch]
        embeddings = [list(map(float, vec)) for vec in embedder(texts)]
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embeddings,
            documents=texts,
            metadatas=[c["metadata"] for c in batch],
        )

    return {"added": len(to_add), "skipped": skipped}


def search_chunks(
    collection,
    query: str,
    embedder,
    n_results: int = 5,
    active_only: bool = True,
    doc_type: str | None = None,
    language: str | None = None,
) -> list[dict]:
    """Run semantic vector search with optional status, type, and language filters."""
    filters = []
    if active_only:
        filters.append({"status": "active"})
    if doc_type:
        filters.append({"type": doc_type})
    if language:
        filters.append({"language": language})

    where = None
    if len(filters) == 1:
        where = filters[0]
    elif len(filters) > 1:
        where = {"$and": filters}

    query_vec = [list(map(float, embedder([query])[0]))]
    res = collection.query(
        query_embeddings=query_vec,
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({
            "chunk_id": cid,
            "score": round(1.0 - float(dist), 4),
            "text": doc,
            "metadata": meta,
        })
    return hits


def export_collection_jsonl(collection, output_path: Path) -> int:
    """Export stored chunks and metadata (without large vectors) to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = collection.get(include=["documents", "metadatas"])
    with output_path.open("w", encoding="utf-8") as f:
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            f.write(json.dumps({"id": cid, "metadata": meta, "text": doc}, ensure_ascii=False) + "\n")
    return len(data["ids"])
