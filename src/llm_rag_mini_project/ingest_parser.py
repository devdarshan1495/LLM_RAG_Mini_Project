#!/usr/bin/env python3
"""
Task 1 - Parser stage for the Harbourlight PDF archive.

Drop every PDF in `Data/`; this script will
  1. classify each PDF into one of the 5 document types (keyword heuristic),
  2. process the WHOLE archive (no sampling; this is a pipeline stage),
  3. extract text + page numbers (PyMuPDF),
  4. fall back to advanced OCR for scanned / garbled pages
     (300 dpi render, stamp/ink removal, shadow + bleed-through cleanup,
      deskew, Tesseract LSTM (English), auto-rotate on low confidence),
  5. extract tables separately (pdfplumber for digital pages,
     OpenCV grid detection + per-cell OCR for scanned pages) -> CSV,
  6. record how many pages needed OCR  -> report.json

Install (from the project root):
  uv sync                                # Python + all pinned dependencies
  # Tesseract engine (English data is bundled; system-level, uv cannot install it)
  Ubuntu : sudo apt install tesseract-ocr tesseract-ocr-eng
  macOS  : brew install tesseract
  Windows: UB-Mannheim installer (English), then add to PATH

Run (no arguments; paths are resolved relative to the project root):
  uv run ingest-parser
  uv run python -m llm_rag_mini_project.ingest_parser

Re-running is safe: each PDF is keyed by the SHA-256 of its bytes, and already
parsed documents are skipped. Outputs always go to `parsed_out/`.
"""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # 1 Tesseract thread per worker process

import csv, hashlib, json, random, re, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pymupdf as fitz  # PyMuPDF (modern name; `fitz` is the deprecated alias)
import numpy as np
import pdfplumber
import pytesseract

# ----------------------------------------------------------------- settings
# Fixed pipeline defaults: no CLI flags. Project root is derived from this file,
# so the stage works regardless of the caller's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "Data"
OUTPUT_DIR = PROJECT_ROOT / "parsed_out"
PROCESS_ALL = True      # pipeline consumes the full archive, not a sample
PER_TYPE = 8            # unused while PROCESS_ALL is True
LANG = "eng"            # archive is English-only
WORKERS = max(1, (os.cpu_count() or 2) - 1)
SEED = 42
FORCE = False           # cached documents are reused on re-runs

MIN_CHARS = 50          # fewer extractable chars than this -> page is "scanned"
OCR_DPI = 300
LOW_CONF = 55           # below this, retry OCR after auto-rotation

# Keyword heuristic per type (English). Edit to taste.
RULES = {
    "vessel_certificate": ["certificate", "imo number", "flag state", "classification society",
                           "solas", "marpol", "load line", "issued under", "gross tonnage", "survey"],
    "port_circular":      ["circular", "port notice", "harbour master", "port authority",
                           "all concerned", "berth", "pilotage", "supersede"],
    "charter_party":      ["charter party", "charterers", "owners", "laytime", "demurrage",
                           "hire", "clause", "voyage charter", "time charter"],
    "inspection_report":  ["inspection", "report", "findings", "deficiency", "deficiencies",
                           "inspector", "observations", "non-conformity", "psc", "recommendation"],
    "customs_notice":     ["customs", "cbic", "notification no", "tariff", "duty", "hs code", "itc (hs)",
                           "export policy", "import policy", "directorate general of foreign trade"],
}


# ------------------------------------------------------------ image helpers
def render(page, dpi=OCR_DPI):
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def deskew(gray):
    """Projection-profile search for the rotation (-5..+5 deg) with sharpest text rows."""
    scale = 800 / gray.shape[1]
    small = cv2.resize(255 - gray, None, fx=scale, fy=scale)
    h, w = small.shape
    best, best_score = 0.0, -1.0
    for a in np.arange(-5, 5.01, 0.25):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        score = np.var(cv2.warpAffine(small, M, (w, h)).sum(axis=1))
        if score > best_score:
            best, best_score = a, score
    if abs(best) < 0.1:
        return gray
    H, W = gray.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), best, 1)
    return cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def preprocess(bgr):
    """Colour stamp/signature removal -> background flattening -> Otsu -> deskew."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray[(hsv[..., 1] > 110) & (hsv[..., 2] > 40)] = 255      # blue/red/purple ink -> white
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
    gray = cv2.divide(gray, bg, scale=255)                     # kills shadows / uneven light
    gray = cv2.medianBlur(gray, 3)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)  # drops faint bleed-through
    return deskew(binary)


def ocr_image(img, lang, psm=3):
    cfg = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
    d = pytesseract.image_to_data(img, lang=lang, config=cfg, output_type=pytesseract.Output.DICT)
    lines, confs = {}, []
    for i, t in enumerate(d["text"]):
        if not t.strip():
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        lines.setdefault(key, []).append(t)
        c = float(d["conf"][i])
        if c >= 0:
            confs.append(c)
    text = "\n".join(" ".join(v) for v in lines.values())
    return text, (sum(confs) / len(confs) if confs else 0.0)


def ocr_page_image(clean, lang):
    text, conf = ocr_image(clean, lang)
    if conf < LOW_CONF:  # maybe the page is sideways / upside-down
        try:
            rot = int(re.search(r"Rotate: (\d+)", pytesseract.image_to_osd(clean, config="--psm 0")).group(1))
            if rot:
                code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot]
                clean = cv2.rotate(clean, code)
                t2, c2 = ocr_image(clean, lang)
                if c2 > conf:
                    text, conf = t2, c2
        except Exception:
            pass
    return text, conf, clean


# ------------------------------------------------------------------ tables
def ocr_tables(clean, lang):
    """Scanned pages: detect ruled grids with OpenCV, OCR each cell -> list of row-lists."""
    h, w = clean.shape
    ink = 255 - clean
    hk = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 30, 25), 1)))
    vk = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 30, 25))))
    grid = cv2.dilate(cv2.bitwise_or(hk, vk), np.ones((3, 3), np.uint8), iterations=2)
    out = []
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=lambda c: cv2.boundingRect(c)[1]):
        x, y, tw, th = cv2.boundingRect(c)
        if tw < 0.3 * w or tw * th < 0.03 * w * h:
            continue
        sub = grid[y:y + th, x:x + tw]
        holes, _ = cv2.findContours(255 - sub, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cells = [cv2.boundingRect(k) for k in holes]
        cells = [b for b in cells if b[2] > 15 and b[3] > 15 and b[2] * b[3] < 0.8 * tw * th]
        if len(cells) < 4:
            continue
        med_h = float(np.median([b[3] for b in cells]))
        cells.sort(key=lambda b: (b[1], b[0]))
        rows, cur, y0 = [], [], None
        for b in cells:                                   # group cells into rows by top edge
            if y0 is None or b[1] - y0 > max(10, 0.4 * med_h):
                if cur:
                    rows.append(sorted(cur, key=lambda r: r[0]))
                cur, y0 = [], b[1]
            cur.append(b)
        rows.append(sorted(cur, key=lambda r: r[0]))
        table = []
        for row in rows:
            vals = []
            for (cx, cy, cw, ch) in row:
                crop = clean[y + cy + 3:y + cy + ch - 3, x + cx + 3:x + cx + cw - 3]
                if crop.size == 0 or (crop < 128).mean() < 0.002:
                    vals.append("")
                    continue
                crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
                vals.append(re.sub(r"\s+", " ", ocr_image(crop, lang, psm=6)[0]).strip())
            table.append(vals)
        out.append(table)
    return out


def native_tables(plumber_page):
    out = []
    try:
        for t in plumber_page.find_tables():
            rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in t.extract()]
            if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                out.append(rows)
    except Exception:
        pass
    return out


# -------------------------------------------------------------- page / doc
def page_needs_ocr(page, text):
    clean = re.sub(r"\s+", "", text)
    if len(clean) < MIN_CHARS:
        return True
    if sum(1 for ch in clean if ch == "\ufffd" or ord(ch) < 32) / len(clean) > 0.1:  # garbled layer
        return True
    area = page.rect.width * page.rect.height
    img_area = sum((i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) for i in page.get_image_info())
    return img_area / area > 0.85 and len(clean) < MIN_CHARS * 4   # full-page scan + stray text


def language_of(text):
    """Documents in this archive are English; only flag pages with no Latin text."""
    return "en" if re.search(r"[A-Za-z]", text) else "unknown"


def classify(name, text):
    t, n = text.lower(), name.lower()
    scores = {k: sum(min(t.count(w), 3) + (3 if w in n else 0) for w in ws) for k, ws in RULES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 3 else "unknown"


def quick_text(path, lang):
    """Text of the first two pages, used only for type detection (OCR page 1 at 150 dpi if scanned)."""
    with fitz.open(path) as d:
        txt = "".join(d[i].get_text() for i in range(min(2, len(d))))
        if len(re.sub(r"\s+", "", txt)) < MIN_CHARS and len(d):
            txt = ocr_image(preprocess(render(d[0], 150)), lang)[0]
    return txt


def doc_id_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def parse_pdf(job):
    path, doc_type, out_dir, lang, force = job
    path = Path(path)
    did = doc_id_of(path)
    cache = Path(out_dir) / "docs" / f"{did}.json"
    if cache.exists() and not force:
        r = json.loads(cache.read_text(encoding="utf-8"))
        r["cached"] = True
        return r
    t0 = time.time()
    res = {"doc_id": did, "file": path.name, "type": doc_type, "pages": [], "tables": [],
           "pages_total": 0, "pages_ocr": 0, "error": None, "cached": False}
    try:
        with fitz.open(path) as d, pdfplumber.open(path) as pl:
            res["pages_total"] = len(d)
            for i, page in enumerate(d):
                text = page.get_text("text", sort=True)
                if page_needs_ocr(page, text):
                    clean = preprocess(render(page))
                    text, conf, clean = ocr_page_image(clean, lang)
                    method, tabs = "ocr", ocr_tables(clean, lang)
                    res["pages_ocr"] += 1
                else:
                    method, conf, tabs = "native", None, native_tables(pl.pages[i])
                res["pages"].append({"doc_id": did, "page": i + 1, "method": method,
                                     "ocr_conf": None if conf is None else round(conf, 1),
                                     "language": language_of(text), "text": text.strip()})
                for n, rows in enumerate(tabs, 1):
                    tid = f"{did}_p{i + 1}_t{n}"
                    tdir = Path(out_dir) / "tables"
                    tdir.mkdir(parents=True, exist_ok=True)
                    with open(tdir / f"{tid}.csv", "w", newline="", encoding="utf-8-sig") as f:
                        csv.writer(f).writerows(rows)
                    res["tables"].append({"table_id": tid, "doc_id": did, "page": i + 1,
                                          "method": method, "rows": len(rows), "csv": f"tables/{tid}.csv"})
    except Exception as e:  # noqa
        res["error"] = f"{type(e).__name__}: {e}"
    res["seconds"] = round(time.time() - t0, 2)
    if not res["error"]:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


# -------------------------------------------------------------------- main
def select_files(files, per_type, take_all, seed, lang):
    random.Random(seed).shuffle(files)
    chosen, buckets = [], {k: 0 for k in RULES}
    for f in files:
        try:
            t = classify(f.name, quick_text(f, lang))
        except Exception:
            t = "unknown"
        if take_all or (t in buckets and buckets[t] < per_type):
            chosen.append((f, t))
            buckets[t] = buckets.get(t, 0) + 1
        if not take_all and all(v >= per_type for v in buckets.values()):
            break
    missing = [k for k, v in buckets.items() if v < per_type and not take_all]
    if missing:
        print(f"WARNING: fewer than {per_type} PDFs found for: {missing} (tune RULES or add files)")
    return chosen


def main():
    t0 = time.time()
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)   # parsed_out/ is always present
    files = sorted(p for p in Path(INPUT_DIR).rglob("*") if p.suffix.lower() == ".pdf")
    print(f"{len(files)} PDFs found in {INPUT_DIR}")
    chosen = select_files(files, PER_TYPE, PROCESS_ALL, SEED, LANG)
    print(f"Selected {len(chosen)} PDFs; parsing with {WORKERS} workers ...")

    jobs = [(str(f), t, str(out), LANG, FORCE) for f, t in chosen]
    with ProcessPoolExecutor(WORKERS) as ex:
        results = list(ex.map(parse_pdf, jobs))

    # ---- outputs
    with open(out / "pages.jsonl", "w", encoding="utf-8") as fp, \
         open(out / "tables.jsonl", "w", encoding="utf-8") as ft, \
         open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fm:
        m = csv.writer(fm)
        m.writerow(["doc_id", "file", "type", "pages", "pages_ocr", "tables", "error"])
        for r in sorted(results, key=lambda r: r["file"]):
            for p in r["pages"]:
                fp.write(json.dumps(p, ensure_ascii=False) + "\n")
            for t in r["tables"]:
                ft.write(json.dumps(t, ensure_ascii=False) + "\n")
            m.writerow([r["doc_id"], r["file"], r["type"], r["pages_total"], r["pages_ocr"],
                        len(r["tables"]), r["error"] or ""])

    ok = [r for r in results if not r["error"]]
    by_type = {}
    for r in ok:
        s = by_type.setdefault(r["type"], {"files": 0, "pages": 0, "ocr_pages": 0, "tables": 0})
        s["files"] += 1; s["pages"] += r["pages_total"]; s["ocr_pages"] += r["pages_ocr"]; s["tables"] += len(r["tables"])
    report = {
        "files_selected": len(results),
        "files_parsed": len(ok),
        "files_from_cache": sum(r["cached"] for r in ok),
        "failures": [{"file": r["file"], "error": r["error"]} for r in results if r["error"]],
        "pages_parsed": sum(r["pages_total"] for r in ok),
        "pages_needing_ocr": sum(r["pages_ocr"] for r in ok),
        "tables_extracted": sum(len(r["tables"]) for r in ok),
        "by_type": by_type,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()