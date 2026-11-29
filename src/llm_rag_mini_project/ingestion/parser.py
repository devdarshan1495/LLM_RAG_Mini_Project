"""Stage 1: Parse PDFs with native text extraction, table extraction, and Tesseract OCR fallback."""

import csv
import hashlib
import io
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pymupdf

from llm_rag_mini_project.config import MIN_TEXT_CHARS_PER_PAGE, OCR_DPI, OCR_LANG

# Strip HTML-to-PDF converter watermarks seen in older notifications
NOISE_LINE_RE = re.compile(
    r"^(pdfcrowd\.com|PRO version|Are you a developer\?.*HTML to PDF API)$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# OCR image preprocessing (ported from the former ingest_parser.py)
# ---------------------------------------------------------------------------

def _deskew(gray: np.ndarray) -> np.ndarray:
    """Rotate the image to align text rows horizontally."""
    scale = 800 / max(gray.shape[1], 1)
    small = cv2.resize(255 - gray, None, fx=scale, fy=scale)
    h, w = small.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-5, 5.01, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        rot = cv2.warpAffine(small, M, (w, h))
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best_angle, best_score = angle, score
    if abs(best_angle) < 0.3:
        return gray
    oh, ow = gray.shape
    M = cv2.getRotationMatrix2D((ow / 2, oh / 2), best_angle, 1)
    return cv2.warpAffine(
        gray, M, (ow, oh),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255,
    )


def _preprocess_ocr_image(png_path: Path) -> None:
    """Remove coloured stamps/signatures, flatten shadows, threshold, and deskew."""
    bgr = cv2.imread(str(png_path))
    if bgr is None:
        return
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Erase coloured ink (blue/red stamps and signatures)
    coloured_ink = (hsv[..., 1] > 110) & (hsv[..., 2] > 40)
    gray[coloured_ink] = 255
    # Flatten uneven lighting and shadows
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
    gray = cv2.divide(gray, bg, scale=255)
    gray = cv2.medianBlur(gray, 3)
    # Otsu binarisation removes faint bleed-through
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = _deskew(binary)
    cv2.imwrite(str(png_path), binary)


def file_sha256(path: Path) -> str:
    """Return a short 12-char SHA-256 digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:12]


def _clean_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if s and not NOISE_LINE_RE.match(s):
            lines.append(s)
    return "\n".join(lines)


def _clean_table(raw_table: list[list]) -> list[list[str]]:
    cleaned = []
    for row in raw_table:
        cells = [" ".join((c or "").split()) for c in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return []
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    keep_cols = [c for c in range(width) if any(r[c] for r in padded)]
    if len(keep_cols) < 2:
        return []
    return [[r[c] for c in keep_cols] for r in padded]


def _tsv_to_ocr_items(tsv_text: str, img_w: int, img_h: int, col_gap: float = 0.022) -> list[dict]:
    """Convert Tesseract TSV output into row-ordered, column-split OCR items."""
    words = []
    # QUOTE_NONE prevents literal quotation marks on scanned pages from swallowing TSV rows.
    for row in csv.DictReader(io.StringIO(tsv_text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != "5":
            continue
        # Remove stray ruled-border pipe characters recognized by Tesseract
        txt = (row.get("text") or "").strip().strip("|").strip()
        if not txt:
            continue
        words.append({
            "x": int(row["left"]) / img_w,
            "y": int(row["top"]) / img_h,
            "w": int(row["width"]) / img_w,
            "text": txt,
        })

    if not words:
        return []

    # Group words into visual y-bands first, then sort left-to-right within each row
    words.sort(key=lambda word: word["y"])
    rows: list[list[dict]] = []
    for word in words:
        if not rows or abs(word["y"] - rows[-1][0]["y"]) > 0.012:
            rows.append([word])
        else:
            rows[-1].append(word)

    items: list[dict] = []
    for row in rows:
        row.sort(key=lambda word: word["x"])
        row_start = len(items)
        for word in row:
            if len(items) > row_start and word["x"] - (items[-1]["x"] + items[-1]["w"]) < col_gap:
                prev = items[-1]
                prev["w"] = max(prev["w"], (word["x"] + word["w"]) - prev["x"])
                prev["text"] += " " + word["text"]
            else:
                items.append(dict(word))
    return items


def _ocr_single_image(task: tuple[Path, int, int, str]) -> tuple[str, list[dict]]:
    img_path, img_w, img_h, lang = task
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    tsv = subprocess.check_output(
        ["tesseract", str(img_path), "stdout", "-l", lang, "--oem", "1", "--psm", "3", "tsv"],
        text=True,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    return str(img_path), _tsv_to_ocr_items(tsv, img_w, img_h)


def _run_ocr_batch(page_images: list[tuple[Path, int, int]]) -> dict[str, list[dict]]:
    """Run Tesseract TSV OCR on rendered page PNGs in parallel."""
    if not page_images:
        return {}
    if not shutil.which("tesseract"):
        raise RuntimeError("Tesseract binary not found. Install via `brew install tesseract`.")

    tasks = [(path, w, h, OCR_LANG) for path, w, h in page_images]
    workers = min(4, len(tasks), os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_ocr_single_image, tasks))


def _is_gapped_row(row: list[dict], min_gap: float = 0.022) -> bool:
    """Return True if at least two items in the same visual row have a column gap."""
    return any(
        row[idx + 1]["x"] - (row[idx]["x"] + row[idx]["w"]) >= min_gap
        for idx in range(len(row) - 1)
    )


def _detect_two_columns(items: list[dict], gap_threshold: float = 0.06) -> tuple[bool, float]:
    """Return (True, midpoint_x) if OCR items form two distinct text columns."""
    if len(items) < 8:
        return False, 0.5
    centers = sorted(item["x"] + item["w"] / 2 for item in items)
    best_gap, best_mid = 0.0, 0.5
    for i in range(len(centers) - 1):
        mid = (centers[i] + centers[i + 1]) / 2
        if 0.25 < mid < 0.75:
            gap = centers[i + 1] - centers[i]
            if gap > best_gap:
                best_gap, best_mid = gap, mid
    return best_gap > gap_threshold, best_mid


def _items_to_text_and_tables_single(items: list[dict]) -> tuple[str, list[list[list[str]]]]:
    """Core single-column text/table reconstruction from OCR items."""
    if not items:
        return "", []

    ordered = sorted(items, key=lambda item: (item["y"], item["x"]))
    rows: list[list[dict]] = []
    for item in ordered:
        if not rows or abs(item["y"] - rows[-1][0]["y"]) > 0.012:
            rows.append([item])
        else:
            rows[-1].append(item)
    for row in rows:
        row.sort(key=lambda item: item["x"])

    gapped_flags = [_is_gapped_row(row) for row in rows]
    tables: list[list[list[str]]] = []
    text_lines: list[str] = []

    # Group contiguous runs of >= 4 gapped multi-column rows as a scanned table
    start = 0
    while start < len(rows):
        if gapped_flags[start]:
            end = start
            while end < len(rows) and (gapped_flags[end] or (end + 1 < len(rows) and gapped_flags[end + 1])):
                end += 1
            if sum(gapped_flags[start:end]) >= 4:
                raw_table = [[cell["text"].strip() for cell in row] for row in rows[start:end]]
                cleaned = _clean_table(raw_table)
                if len(cleaned) >= 2:
                    tables.append(cleaned)
                    start = end
                    continue
        text_lines.append(" ".join(cell["text"].strip() for cell in rows[start]))
        start += 1

    return _clean_text("\n".join(text_lines)), tables


def _ocr_items_to_text_and_tables(items: list[dict]) -> tuple[str, list[list[list[str]]]]:
    """Reconstruct visual reading order, handling two-column layouts."""
    if not items:
        return "", []

    is_two_col, col_mid = _detect_two_columns(items)
    if is_two_col:
        left = [it for it in items if it["x"] + it["w"] / 2 < col_mid]
        right = [it for it in items if it["x"] + it["w"] / 2 >= col_mid]
        lt, ltbl = _items_to_text_and_tables_single(left)
        rt, rtbl = _items_to_text_and_tables_single(right)
        return _clean_text("\n".join(t for t in (lt, rt) if t)), ltbl + rtbl

    return _items_to_text_and_tables_single(items)


def _extract_born_digital(fitz_page: pymupdf.Page, plumber_page) -> tuple[str, list[list[list[str]]]]:
    """Extract tables via pdfplumber and non-table prose via PyMuPDF."""
    found_tables = plumber_page.find_tables()
    tables: list[list[list[str]]] = []
    table_bboxes = []
    for tbl in found_tables:
        cleaned = _clean_table(tbl.extract())
        if len(cleaned) >= 2:
            tables.append(cleaned)
            table_bboxes.append(tbl.bbox)

    # Collect all text blocks with their positions
    all_blocks = [
        (x0, y0, x1, y1, block_text.strip())
        for x0, y0, x1, y1, block_text, *_ in fitz_page.get_text("blocks")
        if isinstance(block_text, str)
    ]

    # Detect two-column layout from block positions
    is_two_col = False
    if len(all_blocks) >= 4:
        page_w = fitz_page.rect.width
        mid = page_w / 2
        left_n = sum(1 for b in all_blocks if (b[0] + b[2]) / 2 < mid * 0.85)
        right_n = sum(1 for b in all_blocks if (b[0] + b[2]) / 2 > mid * 1.15)
        is_two_col = left_n >= 2 and right_n >= 2

    # For single-column pages without tables, use PyMuPDF's default reading order
    if not table_bboxes and not is_two_col:
        return _clean_text(fitz_page.get_text("text")), tables

    # Filter out blocks inside table bounding boxes
    prose_blocks = []
    for x0, y0, x1, y1, text in all_blocks:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in table_bboxes):
            prose_blocks.append((x0, y0, x1, y1, text))

    # Sort blocks by column (left then right) for two-column layouts
    if is_two_col:
        mid = fitz_page.rect.width / 2
        prose_blocks.sort(key=lambda b: (0 if (b[0] + b[2]) / 2 < mid else 1, b[1]))

    return _clean_text("\n".join(b[4] for b in prose_blocks)), tables


def parse_pdf(pdf_path: Path) -> dict:
    """Parse one PDF page-by-page, falling back to Tesseract OCR on scanned pages."""
    pdf_path = Path(pdf_path)
    doc_hash = file_sha256(pdf_path)
    pages_out: list[dict] = []
    ocr_indices: list[int] = []

    with pymupdf.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        for idx in range(len(fitz_doc)):
            raw_text = _clean_text(fitz_doc[idx].get_text("text"))
            if len(raw_text) < MIN_TEXT_CHARS_PER_PAGE:
                ocr_indices.append(idx)
                pages_out.append(
                    {"page_num": idx + 1, "text": "", "used_ocr": True, "tables": []}
                )
            else:
                text, tables = _extract_born_digital(fitz_doc[idx], plumber_doc.pages[idx])
                pages_out.append(
                    {"page_num": idx + 1, "text": text, "used_ocr": False, "tables": tables}
                )

        if ocr_indices:
            with tempfile.TemporaryDirectory() as td:
                png_map: dict[int, Path] = {}
                page_images: list[tuple[Path, int, int]] = []
                for idx in ocr_indices:
                    png = Path(td) / f"page_{idx + 1}.png"
                    pix = fitz_doc[idx].get_pixmap(dpi=OCR_DPI)
                    pix.save(str(png))
                    _preprocess_ocr_image(png)
                    png_map[idx] = png
                    page_images.append((png, pix.width, pix.height))
                ocr_items = _run_ocr_batch(page_images)
                for idx, png in png_map.items():
                    text, tables = _ocr_items_to_text_and_tables(ocr_items.get(str(png), []))
                    pages_out[idx]["text"] = text
                    pages_out[idx]["tables"] = tables

    return {
        "file_name": pdf_path.name,
        "file_path": str(pdf_path),
        "file_hash": doc_hash,
        "page_count": len(pages_out),
        "ocr_pages": len(ocr_indices),
        "pages": pages_out,
    }
