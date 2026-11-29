#!/usr/bin/env python3
"""Task 1: Parser stage for the Harbourlight PDF archive.

Drop every PDF in ``Data/``. This script will:

1. Classify each PDF into one of the five document types using keyword rules.
2. Process the entire archive (there is no sampling in this pipeline stage).
3. Extract text and page numbers with PyMuPDF.
4. Fall back to OCR for scanned or garbled pages. OCR preprocessing includes:
   - Rendering at 300 DPI.
   - Removing coloured stamps and signatures.
   - Cleaning shadows and bleed-through.
   - Deskewing the page.
   - Running Tesseract LSTM OCR in English.
   - Retrying with automatic rotation when confidence is low.
5. Extract tables separately:
   - Use pdfplumber for digital pages.
   - Use OpenCV grid detection and per-cell OCR for scanned pages.
   - Save extracted tables as CSV files.
6. Record how many pages needed OCR in ``report.json``.

Install (from the project root):
    uv sync

Tesseract is a system dependency; uv cannot install it:
    Ubuntu:   sudo apt install tesseract-ocr tesseract-ocr-eng
    macOS:    brew install tesseract
    Windows:  Use the UB-Mannheim installer (English), then add Tesseract to PATH.

Run (no arguments; paths are resolved relative to the project root):
    uv run ingest-parser
    uv run python -m llm_rag_mini_project.ingest_parser

Re-running is safe: each PDF is identified by the SHA-256 hash of its bytes,
and already-parsed documents are skipped. Outputs are written to ``parsed_out/``.
"""

import os

# Limit each Tesseract worker process to one OpenMP thread.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import csv
import hashlib
import json
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pymupdf as fitz  # PyMuPDF; `fitz` is the deprecated alias.
import pytesseract


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The project root is derived from this file, so the script works regardless
# of the directory from which it is launched.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_DIR = PROJECT_ROOT / "Data"
OUTPUT_DIR = PROJECT_ROOT / "parsed_out"

PROCESS_ALL = True  # Process the full archive instead of taking a sample.
PER_TYPE = 8  # Unused while PROCESS_ALL is True.
LANG = "eng"  # The archive is English-only.
WORKERS = max(1, (os.cpu_count() or 2) - 1)
SEED = 42
FORCE = False  # Reuse cached documents on subsequent runs.

MIN_CHARS = 50  # Fewer extracted characters than this means the page is scanned.
OCR_DPI = 300
LOW_CONF = 55  # Retry OCR with rotation when confidence is below this value.

# English keywords used to classify each document type.
RULES = {
    "vessel_certificate": [
        "certificate",
        "imo number",
        "flag state",
        "classification society",
        "solas",
        "marpol",
        "load line",
        "issued under",
        "gross tonnage",
        "survey",
    ],
    "port_circular": [
        "circular",
        "port notice",
        "harbour master",
        "port authority",
        "all concerned",
        "berth",
        "pilotage",
        "supersede",
    ],
    "charter_party": [
        "charter party",
        "charterers",
        "owners",
        "laytime",
        "demurrage",
        "hire",
        "clause",
        "voyage charter",
        "time charter",
    ],
    "inspection_report": [
        "inspection",
        "report",
        "findings",
        "deficiency",
        "deficiencies",
        "inspector",
        "observations",
        "non-conformity",
        "psc",
        "recommendation",
    ],
    "customs_notice": [
        "customs",
        "cbic",
        "notification no",
        "tariff",
        "duty",
        "hs code",
        "itc (hs)",
        "export policy",
        "import policy",
        "directorate general of foreign trade",
    ],
}


# ---------------------------------------------------------------------------
# Image rendering and preprocessing
# ---------------------------------------------------------------------------

def render(page, dpi=OCR_DPI):
    """Render a PDF page as an OpenCV-compatible BGR image."""
    pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    image = np.frombuffer(pixmap.samples, np.uint8).reshape(
        pixmap.height,
        pixmap.width,
        3,
    )
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def deskew(gray):
    """Find the rotation (-5 to +5 degrees) that best aligns the text rows."""
    scale = 800 / gray.shape[1]
    small_image = cv2.resize(255 - gray, None, fx=scale, fy=scale)
    height, width = small_image.shape

    best_angle = 0.0
    best_score = -1.0

    for angle in np.arange(-5, 5.01, 0.25):
        rotation_matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2),
            angle,
            1,
        )
        rotated_image = cv2.warpAffine(
            small_image,
            rotation_matrix,
            (width, height),
        )
        score = np.var(rotated_image.sum(axis=1))

        if score > best_score:
            best_angle = angle
            best_score = score

    if abs(best_angle) < 0.1:
        return gray

    original_height, original_width = gray.shape
    rotation_matrix = cv2.getRotationMatrix2D(
        (original_width / 2, original_height / 2),
        best_angle,
        1,
    )
    return cv2.warpAffine(
        gray,
        rotation_matrix,
        (original_width, original_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def preprocess(bgr):
    """Remove coloured ink, flatten the background, threshold, and deskew."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Make blue, red, and purple ink (such as stamps and signatures) white.
    coloured_ink = (hsv[..., 1] > 110) & (hsv[..., 2] > 40)
    gray[coloured_ink] = 255

    # Flatten shadows and uneven lighting.
    background = cv2.medianBlur(
        cv2.dilate(gray, np.ones((7, 7), np.uint8)),
        21,
    )
    gray = cv2.divide(gray, background, scale=255)
    gray = cv2.medianBlur(gray, 3)

    # Otsu thresholding helps remove faint bleed-through.
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    return deskew(binary)


def ocr_image(img, lang, psm=3):
    """Run Tesseract and return the extracted text and average confidence."""
    config = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
    data = pytesseract.image_to_data(
        img,
        lang=lang,
        config=config,
        output_type=pytesseract.Output.DICT,
    )

    lines = {}
    confidences = []

    for index, word in enumerate(data["text"]):
        if not word.strip():
            continue

        line_key = (
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index],
        )
        lines.setdefault(line_key, []).append(word)

        confidence = float(data["conf"][index])
        if confidence >= 0:
            confidences.append(confidence)

    text = "\n".join(" ".join(words) for words in lines.values())
    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else 0.0
    )
    return text, average_confidence


def ocr_page_image(clean, lang):
    """OCR a page and retry after automatic rotation when confidence is low."""
    text, confidence = ocr_image(clean, lang)

    if confidence < LOW_CONF:
        try:
            orientation_data = pytesseract.image_to_osd(
                clean,
                config="--psm 0",
            )
            rotation = int(
                re.search(r"Rotate: (\d+)", orientation_data).group(1)
            )

            if rotation:
                rotation_codes = {
                    90: cv2.ROTATE_90_CLOCKWISE,
                    180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
                }
                clean = cv2.rotate(clean, rotation_codes[rotation])

                rotated_text, rotated_confidence = ocr_image(clean, lang)
                if rotated_confidence > confidence:
                    text = rotated_text
                    confidence = rotated_confidence

        except Exception:
            pass

    return text, confidence, clean


# ---------------------------------------------------------------------------
# Table extraction
# ---------------------------------------------------------------------------

def ocr_tables(clean, lang):
    """Detect ruled tables in scanned pages and OCR their individual cells."""
    height, width = clean.shape
    ink = 255 - clean

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(width // 30, 25), 1),
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(height // 30, 25)),
    )

    horizontal_lines = cv2.morphologyEx(
        ink,
        cv2.MORPH_OPEN,
        horizontal_kernel,
    )
    vertical_lines = cv2.morphologyEx(
        ink,
        cv2.MORPH_OPEN,
        vertical_kernel,
    )
    grid = cv2.dilate(
        cv2.bitwise_or(horizontal_lines, vertical_lines),
        np.ones((3, 3), np.uint8),
        iterations=2,
    )

    tables = []
    contours, _ = cv2.findContours(
        grid,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    # Process detected table regions from top to bottom.
    sorted_contours = sorted(
        contours,
        key=lambda contour: cv2.boundingRect(contour)[1],
    )

    for contour in sorted_contours:
        x, y, table_width, table_height = cv2.boundingRect(contour)

        if table_width < 0.3 * width or table_width * table_height < 0.03 * width * height:
            continue

        table_region = grid[y:y + table_height, x:x + table_width]
        cell_contours, _ = cv2.findContours(
            255 - table_region,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cells = [cv2.boundingRect(cell) for cell in cell_contours]
        cells = [
            cell
            for cell in cells
            if cell[2] > 15
            and cell[3] > 15
            and cell[2] * cell[3] < 0.8 * table_width * table_height
        ]

        if len(cells) < 4:
            continue

        median_cell_height = float(np.median([cell[3] for cell in cells]))
        cells.sort(key=lambda cell: (cell[1], cell[0]))

        # Group cell rectangles into rows using their top edges.
        rows = []
        current_row = []
        current_row_y = None

        for cell in cells:
            if (
                current_row_y is None
                or cell[1] - current_row_y > max(10, 0.4 * median_cell_height)
            ):
                if current_row:
                    rows.append(
                        sorted(current_row, key=lambda item: item[0])
                    )
                current_row = []
                current_row_y = cell[1]

            current_row.append(cell)

        rows.append(sorted(current_row, key=lambda item: item[0]))

        table = []
        for row in rows:
            values = []

            for cell_x, cell_y, cell_width, cell_height in row:
                crop = clean[
                    y + cell_y + 3:y + cell_y + cell_height - 3,
                    x + cell_x + 3:x + cell_x + cell_width - 3,
                ]

                if crop.size == 0 or (crop < 128).mean() < 0.002:
                    values.append("")
                    continue

                crop = cv2.copyMakeBorder(
                    crop,
                    10,
                    10,
                    10,
                    10,
                    cv2.BORDER_CONSTANT,
                    value=255,
                )
                cell_text = ocr_image(crop, lang, psm=6)[0]
                values.append(re.sub(r"\s+", " ", cell_text).strip())

            table.append(values)

        tables.append(table)

    return tables


def native_tables(plumber_page):
    """Extract tables from a page that already contains digital text."""
    tables = []

    try:
        for detected_table in plumber_page.find_tables():
            rows = [
                [(cell or "").replace("\n", " ").strip() for cell in row]
                for row in detected_table.extract()
            ]

            if len(rows) >= 2 and max(len(row) for row in rows) >= 2:
                tables.append(rows)

    except Exception:
        pass

    return tables


# ---------------------------------------------------------------------------
# Page and document helpers
# ---------------------------------------------------------------------------

def page_needs_ocr(page, text):
    """Decide whether a page's text layer is missing, garbled, or scan-based."""
    clean_text = re.sub(r"\s+", "", text)

    if len(clean_text) < MIN_CHARS:
        return True

    invalid_character_count = sum(
        1
        for character in clean_text
        if character == "\ufffd" or ord(character) < 32
    )
    if invalid_character_count / len(clean_text) > 0.1:
        return True

    page_area = page.rect.width * page.rect.height
    image_area = sum(
        (image_info["bbox"][2] - image_info["bbox"][0])
        * (image_info["bbox"][3] - image_info["bbox"][1])
        for image_info in page.get_image_info()
    )

    # A full-page scan may contain a small amount of stray digital text.
    return image_area / page_area > 0.85 and len(clean_text) < MIN_CHARS * 4


def language_of(text):
    """Flag pages that contain no Latin text as unknown."""
    return "en" if re.search(r"[A-Za-z]", text) else "unknown"


def classify(name, text):
    """Classify a document using keyword counts in its name and text."""
    lower_text = text.lower()
    lower_name = name.lower()

    scores = {
        document_type: sum(
            min(lower_text.count(keyword), 3)
            + (3 if keyword in lower_name else 0)
            for keyword in keywords
        )
        for document_type, keywords in RULES.items()
    }

    best_type = max(scores, key=scores.get)
    return best_type if scores[best_type] >= 3 else "unknown"


def quick_text(path, lang):
    """Get the first two pages' text for classification.

    If those pages have too little extractable text, OCR the first page at
    150 DPI. This is only used for document-type detection.
    """
    with fitz.open(path) as document:
        text = "".join(
            document[page_index].get_text()
            for page_index in range(min(2, len(document)))
        )

        if len(re.sub(r"\s+", "", text)) < MIN_CHARS and len(document):
            first_page_image = preprocess(render(document[0], 150))
            text = ocr_image(first_page_image, lang)[0]

    return text


def doc_id_of(path):
    """Return the first 16 characters of the PDF's SHA-256 hash."""
    file_hash = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            file_hash.update(chunk)

    return file_hash.hexdigest()[:16]


def parse_pdf(job):
    """Parse one PDF and return its page, table, and processing metadata."""
    path, doc_type, out_dir, lang, force = job
    path = Path(path)

    document_id = doc_id_of(path)
    cache_path = Path(out_dir) / "docs" / f"{document_id}.json"

    # Reuse a previously parsed result unless forced to parse again.
    if cache_path.exists() and not force:
        result = json.loads(cache_path.read_text(encoding="utf-8"))
        result["cached"] = True
        return result

    start_time = time.time()
    result = {
        "doc_id": document_id,
        "file": path.name,
        "type": doc_type,
        "pages": [],
        "tables": [],
        "pages_total": 0,
        "pages_ocr": 0,
        "error": None,
        "cached": False,
    }

    try:
        with fitz.open(path) as pdf_document, pdfplumber.open(path) as plumber_document:
            result["pages_total"] = len(pdf_document)

            for page_index, page in enumerate(pdf_document):
                text = page.get_text("text", sort=True)

                if page_needs_ocr(page, text):
                    clean_image = preprocess(render(page))
                    text, confidence, clean_image = ocr_page_image(
                        clean_image,
                        lang,
                    )
                    method = "ocr"
                    extracted_tables = ocr_tables(clean_image, lang)
                    result["pages_ocr"] += 1

                else:
                    method = "native"
                    confidence = None
                    extracted_tables = native_tables(
                        plumber_document.pages[page_index]
                    )

                result["pages"].append(
                    {
                        "doc_id": document_id,
                        "page": page_index + 1,
                        "method": method,
                        "ocr_conf": (
                            None
                            if confidence is None
                            else round(confidence, 1)
                        ),
                        "language": language_of(text),
                        "text": text.strip(),
                    }
                )

                # Save each extracted table as a separate CSV file.
                for table_number, rows in enumerate(extracted_tables, 1):
                    table_id = f"{document_id}_p{page_index + 1}_t{table_number}"
                    tables_dir = Path(out_dir) / "tables"
                    tables_dir.mkdir(parents=True, exist_ok=True)

                    table_path = tables_dir / f"{table_id}.csv"
                    with open(
                        table_path,
                        "w",
                        newline="",
                        encoding="utf-8-sig",
                    ) as table_file:
                        csv.writer(table_file).writerows(rows)

                    result["tables"].append(
                        {
                            "table_id": table_id,
                            "doc_id": document_id,
                            "page": page_index + 1,
                            "method": method,
                            "rows": len(rows),
                            "csv": f"tables/{table_id}.csv",
                        }
                    )

    except Exception as error:  # Keep the error in the result for the report.
        result["error"] = f"{type(error).__name__}: {error}"

    result["seconds"] = round(time.time() - start_time, 2)

    if not result["error"]:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(result, ensure_ascii=False),
            encoding="utf-8",
        )

    return result


# ---------------------------------------------------------------------------
# File selection and pipeline entry point
# ---------------------------------------------------------------------------

def select_files(files, per_type, take_all, seed, lang):
    """Classify PDFs and select either the full archive or a per-type sample."""
    random.Random(seed).shuffle(files)

    chosen_files = []
    type_counts = {document_type: 0 for document_type in RULES}

    for file_path in files:
        try:
            document_type = classify(
                file_path.name,
                quick_text(file_path, lang),
            )
        except Exception:
            document_type = "unknown"

        if take_all or (
            document_type in type_counts
            and type_counts[document_type] < per_type
        ):
            chosen_files.append((file_path, document_type))
            type_counts[document_type] = type_counts.get(document_type, 0) + 1

        if not take_all and all(
            count >= per_type for count in type_counts.values()
        ):
            break

    missing_types = [
        document_type
        for document_type, count in type_counts.items()
        if count < per_type and not take_all
    ]
    if missing_types:
        print(
            f"WARNING: fewer than {per_type} PDFs found for: {missing_types} "
            "(tune RULES or add files)"
        )

    return chosen_files


def main():
    """Run the complete PDF parsing pipeline and write its output files."""
    start_time = time.time()
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(
        path
        for path in Path(INPUT_DIR).rglob("*")
        if path.suffix.lower() == ".pdf"
    )
    print(f"{len(pdf_files)} PDFs found in {INPUT_DIR}")

    chosen_files = select_files(
        pdf_files,
        PER_TYPE,
        PROCESS_ALL,
        SEED,
        LANG,
    )
    print(
        f"Selected {len(chosen_files)} PDFs; "
        f"parsing with {WORKERS} workers ..."
    )

    jobs = [
        (str(file_path), document_type, str(output_dir), LANG, FORCE)
        for file_path, document_type in chosen_files
    ]

    with ProcessPoolExecutor(WORKERS) as executor:
        results = list(executor.map(parse_pdf, jobs))

    # Write the page records, table records, and document manifest.
    with open(output_dir / "pages.jsonl", "w", encoding="utf-8") as pages_file, \
         open(output_dir / "tables.jsonl", "w", encoding="utf-8") as tables_file, \
         open(
             output_dir / "manifest.csv",
             "w",
             newline="",
             encoding="utf-8",
         ) as manifest_file:
        manifest_writer = csv.writer(manifest_file)
        manifest_writer.writerow(
            ["doc_id", "file", "type", "pages", "pages_ocr", "tables", "error"]
        )

        for result in sorted(results, key=lambda item: item["file"]):
            for page in result["pages"]:
                pages_file.write(
                    json.dumps(page, ensure_ascii=False) + "\n"
                )

            for table in result["tables"]:
                tables_file.write(
                    json.dumps(table, ensure_ascii=False) + "\n"
                )

            manifest_writer.writerow(
                [
                    result["doc_id"],
                    result["file"],
                    result["type"],
                    result["pages_total"],
                    result["pages_ocr"],
                    len(result["tables"]),
                    result["error"] or "",
                ]
            )

    successful_results = [result for result in results if not result["error"]]

    # Calculate totals for each document type.
    by_type = {}
    for result in successful_results:
        type_summary = by_type.setdefault(
            result["type"],
            {
                "files": 0,
                "pages": 0,
                "ocr_pages": 0,
                "tables": 0,
            },
        )
        type_summary["files"] += 1
        type_summary["pages"] += result["pages_total"]
        type_summary["ocr_pages"] += result["pages_ocr"]
        type_summary["tables"] += len(result["tables"])

    report = {
        "files_selected": len(results),
        "files_parsed": len(successful_results),
        "files_from_cache": sum(
            result["cached"] for result in successful_results
        ),
        "failures": [
            {"file": result["file"], "error": result["error"]}
            for result in results
            if result["error"]
        ],
        "pages_parsed": sum(
            result["pages_total"] for result in successful_results
        ),
        "pages_needing_ocr": sum(
            result["pages_ocr"] for result in successful_results
        ),
        "tables_extracted": sum(
            len(result["tables"]) for result in successful_results
        ),
        "by_type": by_type,
        "seconds": round(time.time() - start_time, 1),
    }

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
