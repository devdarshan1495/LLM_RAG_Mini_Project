"""Stage 2: Type-aware chunking strategies and deterministic chunk IDs."""

import hashlib
import re

from llm_rag_mini_project.config import CHUNKING_CONFIG

# Split on numbered clauses ("1.", "6.1"), lettered bullets ("(a)", "i."), or "Para 2.52".
CLAUSE_BOUNDARY_RE = re.compile(
    r"(?mx)(?=^\s*(?:"
    r"(?:\d+(?:\.\d+)+|\d+\.)(?=\s)"
    r"|\(\s*[a-z0-9]{1,3}\s*\)(?=\s)"
    r"|[ivxlcdm]{1,4}\.(?=\s)"
    r"|[a-z]\.(?=\s)"
    r"|Para\s+\d+(?:\.\d+)*"
    r"))",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.।?!])\s+")


def make_chunk_id(document_id: str, version: int, chunk_index: int, text: str) -> str:
    """Create a deterministic chunk ID so reruns update rather than duplicate."""
    payload = f"{document_id}|v{version}|{chunk_index}|{text}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:10]
    return f"{document_id}_v{version}_c{chunk_index:04d}_{digest}"


def _format_page_range(pages: list[int]) -> str:
    if not pages:
        return "1"
    first_page, last_page = min(pages), max(pages)
    return str(first_page) if first_page == last_page else f"{first_page}-{last_page}"


def _snap_word_start(text: str, pos: int) -> int:
    """Advance pos past any partial word so overlap never starts mid-word."""
    if pos <= 0 or pos >= len(text) or text[pos - 1].isspace():
        return pos
    next_space = text.find(" ", pos)
    return next_space + 1 if next_space != -1 else pos


def _sliding_windows(
    text: str, window_size: int, overlap: int, prefer_sentence: bool = False
) -> list[tuple[int, int]]:
    """Yield (start, end) character spans aligned to sentence/word boundaries."""
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + window_size)
        if end < len(text):
            halfway = start + window_size // 2
            split_at = -1
            if prefer_sentence:
                sent_end = max(text.rfind(". ", halfway, end), text.rfind("; ", halfway, end))
                if sent_end > start:
                    split_at = sent_end + 1
            if split_at == -1:
                space_pos = text.rfind(" ", halfway, end)
                if space_pos > start:
                    split_at = space_pos
            if split_at != -1:
                end = split_at

        spans.append((start, end))
        if end >= len(text):
            break
        next_start = _snap_word_start(text, max(end - overlap, start + 1))
        start = next_start if next_start > start else end
    return spans


def chunk_fixed_window(pages: list[dict], chunk_size: int = 800, overlap: int = 120) -> list[dict]:
    """Sliding character window over full prose text, preserving page range."""
    page_spans: list[tuple[int, int, int]] = []
    parts: list[str] = []
    cursor = 0

    for page in pages:
        clean_page = " ".join(page["text"].split())
        if not clean_page:
            continue
        if parts:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(clean_page)
        cursor += len(clean_page)
        page_spans.append((start, cursor, page["page_num"]))

    full_text = "".join(parts)
    if not full_text:
        return []

    chunks = []
    for start, end in _sliding_windows(full_text, chunk_size, overlap):
        piece = full_text[start:end].strip()
        if piece:
            pages_hit = [pg for s, e, pg in page_spans if e > start and s < end]
            chunks.append({"text": piece, "page_range": _format_page_range(pages_hit), "kind": "prose"})
    return chunks


def chunk_clause_aware(pages: list[dict], max_chars: int = 1100, overlap: int = 100) -> list[dict]:
    """Keep numbered clauses intact; only pack adjacent small clauses up to max_chars."""
    clauses: list[tuple[str, int]] = []
    for page in pages:
        raw_text = page["text"].strip()
        if not raw_text:
            continue
        for block in CLAUSE_BOUNDARY_RE.split(raw_text):
            cleaned = " ".join(block.split())
            if cleaned:
                clauses.append((cleaned, page["page_num"]))

    if not clauses:
        return []

    chunks: list[dict] = []
    current_clauses: list[str] = []
    current_pages: list[int] = []
    current_chars = 0

    def flush():
        nonlocal current_clauses, current_pages, current_chars
        if current_clauses:
            chunks.append({
                "text": "\n".join(current_clauses),
                "page_range": _format_page_range(current_pages),
                "kind": "clause",
            })
            current_clauses, current_pages, current_chars = [], [], 0

    for clause_text, page_num in clauses:
        if len(clause_text) > max_chars:
            flush()
            norm = " ".join(clause_text.split())
            for start, end in _sliding_windows(norm, max_chars, overlap, prefer_sentence=True):
                piece = norm[start:end].strip()
                if piece:
                    chunks.append({"text": piece, "page_range": str(page_num), "kind": "clause"})
            continue

        if current_clauses and current_chars + len(clause_text) + 1 > max_chars:
            flush()
        current_clauses.append(clause_text)
        current_pages.append(page_num)
        current_chars += len(clause_text) + 1

    flush()
    return chunks


def chunk_sentence_aware(pages: list[dict], chunk_size: int = 800, overlap: int = 120) -> list[dict]:
    """Sentence-boundary chunking supporting both English '.' and Hindi danda '।'."""
    sentences: list[tuple[str, int]] = []
    for page in pages:
        clean_page = " ".join(page["text"].split())
        if not clean_page:
            continue
        for sentence in SENTENCE_SPLIT_RE.split(clean_page):
            cleaned = sentence.strip()
            if cleaned:
                sentences.append((cleaned, page["page_num"]))

    if not sentences:
        return []

    chunks: list[dict] = []
    buf: list[str] = []
    buf_pages: list[int] = []
    buf_chars = 0

    for sentence, page_num in sentences:
        if len(sentence) > chunk_size:
            if buf:
                chunks.append({"text": " ".join(buf), "page_range": _format_page_range(buf_pages), "kind": "bilingual"})
                buf, buf_pages, buf_chars = [], [], 0
            for start, end in _sliding_windows(sentence, chunk_size, overlap, prefer_sentence=True):
                piece = sentence[start:end].strip()
                if piece:
                    chunks.append({"text": piece, "page_range": str(page_num), "kind": "bilingual"})
            continue

        if buf and buf_chars + len(sentence) + 1 > chunk_size:
            chunks.append({"text": " ".join(buf), "page_range": _format_page_range(buf_pages), "kind": "bilingual"})
            # Keep trailing sentences within the overlap budget for context continuity
            kept, kept_pages, kept_chars = [], [], 0
            for prev_sent, prev_page in reversed(list(zip(buf, buf_pages))):
                if kept_chars + len(prev_sent) + 1 > overlap:
                    break
                kept.insert(0, prev_sent)
                kept_pages.insert(0, prev_page)
                kept_chars += len(prev_sent) + 1
            buf, buf_pages, buf_chars = kept, kept_pages, kept_chars

        buf.append(sentence)
        buf_pages.append(page_num)
        buf_chars += len(sentence) + 1

    if buf:
        chunks.append({"text": " ".join(buf), "page_range": _format_page_range(buf_pages), "kind": "bilingual"})
    return chunks


def chunk_table_row_aware(
    table: list[list[str]], page_num: int, rows_per_chunk: int = 10, max_chars: int = 1100
) -> list[dict]:
    """Chunk a table by complete rows, repeating column headers in every chunk."""
    if len(table) < 2:
        return []

    # Leading single-cell rows act as table captions; the first multi-cell row is the header
    caption_lines = []
    header_idx = 0
    for idx, row in enumerate(table):
        non_empty = [cell for cell in row if cell]
        if len(non_empty) >= 2:
            header_idx = idx
            break
        caption_lines.append(" ".join(non_empty))

    header = table[header_idx]
    data_rows = table[header_idx + 1 :]
    if not data_rows:
        return []

    prefix = ("\n".join(caption_lines) + "\n") if caption_lines else ""
    header_line = " | ".join(cell for cell in header if cell) or " | ".join(header)
    header_block = f"{prefix}{header_line}\n---\n"

    chunks = []
    row_batch: list[str] = []
    batch_chars = len(header_block)

    for row in data_rows:
        row_line = " | ".join(cell for cell in row if cell) if any(row) else ""
        if not row_line:
            continue
        if row_batch and (len(row_batch) >= rows_per_chunk or batch_chars + len(row_line) + 1 > max_chars):
            chunks.append({"text": header_block + "\n".join(row_batch), "page_range": str(page_num), "kind": "table"})
            row_batch = []
            batch_chars = len(header_block)
        row_batch.append(row_line)
        batch_chars += len(row_line) + 1

    if row_batch:
        chunks.append({"text": header_block + "\n".join(row_batch), "page_range": str(page_num), "kind": "table"})
    return chunks


def chunk_document(parsed_doc: dict, doc_meta: dict, config_override: dict | None = None) -> list[dict]:
    """Chunk prose according to document type and tables with row-aware grouping."""
    cfg = config_override or CHUNKING_CONFIG[doc_meta["type"]]
    strategy = cfg["strategy"]
    pages = parsed_doc["pages"]

    if strategy == "clause_aware":
        raw_chunks = chunk_clause_aware(pages, max_chars=cfg.get("max_chars", 1100), overlap=cfg.get("overlap", 100))
    elif strategy == "sentence_aware":
        raw_chunks = chunk_sentence_aware(pages, chunk_size=cfg.get("chunk_size", 800), overlap=cfg.get("overlap", 120))
    elif strategy in ("fixed_window", "row_aware"):
        # Fixed window handles circulars/notices as well as surrounding prose in table-heavy docs
        raw_chunks = chunk_fixed_window(pages, chunk_size=cfg.get("chunk_size", 800), overlap=cfg.get("overlap", 120))
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    table_cfg = CHUNKING_CONFIG["tabular_schedule"]
    rows_per_chunk = cfg.get("rows_per_chunk", table_cfg["rows_per_chunk"])
    max_table_chars = cfg.get("max_chars", table_cfg["max_chars"])
    for page in pages:
        for table in page["tables"]:
            raw_chunks.extend(
                chunk_table_row_aware(table, page["page_num"], rows_per_chunk=rows_per_chunk, max_chars=max_table_chars)
            )

    # Attach Task 3 metadata and a deterministic chunk ID to every chunk
    chunks_with_meta = []
    for idx, chunk in enumerate(raw_chunks):
        chunk_id = make_chunk_id(doc_meta["document_id"], doc_meta["version"], idx, chunk["text"])
        meta = {
            "document_id": doc_meta["document_id"],
            "series_id": doc_meta["series_id"],
            "file_name": doc_meta["file_name"],
            "file_hash": doc_meta["file_hash"],
            "type": doc_meta["type"],
            "chunk_kind": chunk["kind"],
            "strategy": strategy if chunk["kind"] != "table" else "row_aware",
            "title": doc_meta["title"],
            "date": doc_meta["date"],
            "page_range": chunk["page_range"],
            "language": doc_meta["language"],
            "version": doc_meta["version"],
            "status": doc_meta["status"],
            "superseded_by": doc_meta["superseded_by"],
        }
        chunks_with_meta.append({"id": chunk_id, "text": chunk["text"], "metadata": meta})

    return chunks_with_meta
