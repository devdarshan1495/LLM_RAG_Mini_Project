"""Extract normalized document metadata, language, structural type, and version series."""

import re
from datetime import datetime

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
CLAUSE_RE = re.compile(r"(?m)^\s*(?:\d+(?:\.\d+)*\.|\([a-z0-9]+\)|Para\s+\d+)")

MONTH_FIXES = {
    "febrtary": "February",
    "septem ber": "September",
    "januray": "January",
    "novem ber": "November",
    "decem ber": "December",
}

SERIES_RULES = [
    ("series_halal_certification", lambda s: "halal certification" in s),
    ("series_rodtep_rates", lambda s: "rodtep" in s and ("rationalisation" in s or "restoration" in s)),
    ("series_rodtep_continuation", lambda s: "continuation of rodtep" in s),
    ("series_relief_epm", lambda s: "65/2025-26" in s or "geopolitical disruptions" in s or "relief" in s),
    ("series_wheat_flour_export", lambda s: "wheat flour" in s or "hs code 1101" in s),
    ("series_wheat_export", lambda s: "export policy of wheat" in s and "flour" not in s),
    ("series_hsn_1006_rice", lambda s: "hsn 1006" in s),
    ("series_itchs_import_sync", lambda s: "syncing of itc (hs)" in s),
]


def detect_language(text: str) -> str:
    """Detect English ('en'), Hindi ('hi'), or mixed ('en+hi')."""
    has_hi = bool(DEVANAGARI_RE.search(text))
    has_en = bool(re.search(r"[A-Za-z]", text))
    if has_hi and has_en:
        return "en+hi"
    if has_hi:
        return "hi"
    return "en"


def _clean_ocr_noise(text: str) -> str:
    text = re.sub(r"2O(\d{2})\b", r"20\1", text)
    text = text.replace("lndia", "India").replace("lndustry", "Industry")
    text = text.replace("3l't", "31st").replace("March 91", "March 31")
    for bad, good in MONTH_FIXES.items():
        text = re.sub(bad, good, text, flags=re.IGNORECASE)
    return " ".join(text.split())


def extract_title(parsed_doc: dict) -> str:
    """Extract the Subject line or Notification header from page 1."""
    p1_lines = [ln.strip() for ln in parsed_doc["pages"][0]["text"].splitlines() if ln.strip()]
    for i, ln in enumerate(p1_lines):
        if re.match(r"^Subject\s*[:\-]", ln, re.IGNORECASE):
            parts = [re.sub(r"^Subject\s*[:\-]+\s*", "", ln, flags=re.IGNORECASE)]
            for nxt in p1_lines[i + 1 : i + 3]:
                if re.match(r"^(S\.O\.|In exercise|No\.|Notification|Dated)", nxt, re.IGNORECASE):
                    break
                parts.append(nxt)
                if re.search(r"reg(?:arding)?\.?$", nxt, re.IGNORECASE):
                    break
            title = _clean_ocr_noise(" ".join(parts))
            title = re.sub(r"\s*[-–—]?\s*reg(?:arding)?\.?$", "", title, flags=re.IGNORECASE)
            return title.lstrip("-–— ").strip()

    for ln in p1_lines:
        if re.search(r"(Notification|Public Notice|Corrigendum)", ln, re.IGNORECASE):
            return _clean_ocr_noise(ln)[:120]

    return parsed_doc["file_name"].removesuffix(".pdf").replace("_", " ")


DATE_PATTERNS = [
    # "23 February 2026" or "23 Feb 2026"
    (re.compile(r"\b(\d{1,2})\s+([A-Za-z]+),?\s*(20\d{2})\b"), ("%d %B %Y", "%d %b %Y"), lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}"),
    # "March 31, 2026"
    (re.compile(r"\b([A-Za-z]+)\s+(\d{1,2}),?\s*(20\d{2})\b"), ("%B %d %Y", "%b %d %Y"), lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}"),
    # "23.02.2026" or "20/08/2026"
    (re.compile(r"\b(\d{1,2})\s*[.\-/]\s*(\d{1,2})\s*[.\-/]\s*(20\d{2})\b"), ("%d-%m-%Y",), lambda m: f"{int(m.group(1)):02d}-{int(m.group(2)):02d}-{m.group(3)}"),
]


def _parse_date_text(text: str) -> str | None:
    # Fix common OCR date glitches (e.g., "3oS", "23'd", "09™", "24»", "§", "20 | 08/2026")
    text = _clean_ocr_noise(text).replace("§", "5")
    text = re.sub(r"\b3oS", "30 ", text)
    text = re.sub(r"\s*\|\s*", "/", text)
    text = re.sub(r"\b(\d{1,2})\s*(?:['\"”’‘]?[stndrdh*]{1,2}|™|&|\"|»)(?=\s|,|$)", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d{1,2})([A-Za-z]+)", r"\1 \2", text)
    text = re.sub(r"([A-Za-z]+)(\d{4})", r"\1 \2", text)

    for pattern, formats, build_str in DATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        candidate = build_str(match)
        for fmt in formats:
            try:
                return datetime.strptime(candidate, fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
    return None


def extract_date(parsed_doc: dict) -> str:
    """Extract ISO date (YYYY-MM-DD) from the Dated line first, then header text."""
    lines = [ln.strip() for ln in parsed_doc["pages"][0]["text"].splitlines()[:18] if ln.strip()]
    for ln in lines:
        if re.search(r"\bDated\b", ln, re.IGNORECASE):
            if parsed := _parse_date_text(ln):
                return parsed

    header = "\n".join(lines)
    if parsed := _parse_date_text(header):
        return parsed

    ym = re.search(r"(20\d{2})", f"{parsed_doc['file_name']} {header}")
    return f"{ym.group(1)}-01-01" if ym else "1970-01-01"


def classify_doc_type(parsed_doc: dict, language: str) -> str:
    """Assign a structural document type used to select the chunking strategy."""
    if language in ("hi", "en+hi"):
        return "bilingual_notice"

    total_tables = sum(len(p["tables"]) for p in parsed_doc["pages"])
    all_text = "\n".join(p["text"] for p in parsed_doc["pages"])
    clause_hits = len(CLAUSE_RE.findall(all_text))

    if total_tables >= 2:
        return "tabular_schedule"
    if clause_hits >= 5 or (parsed_doc["page_count"] >= 3 and clause_hits >= 3):
        return "clause_document"
    if parsed_doc["ocr_pages"] == 0:
        return "circular"
    return "scanned_notice"


def infer_series_id(title: str, file_hash: str) -> str:
    """Map related circular revisions to a shared logical series_id."""
    low = title.lower()
    for series_id, matcher in SERIES_RULES:
        if matcher(low):
            return series_id
    return f"doc_{file_hash}"


def build_document_metadata(parsed_doc: dict) -> dict:
    """Build base metadata dictionary for a parsed PDF before version resolution."""
    all_text = "\n".join(p["text"] for p in parsed_doc["pages"])
    language = detect_language(all_text)
    title = extract_title(parsed_doc)
    date = extract_date(parsed_doc)
    doc_type = classify_doc_type(parsed_doc, language)
    series_id = infer_series_id(title, parsed_doc["file_hash"])

    return {
        "document_id": f"doc_{parsed_doc['file_hash']}",
        "series_id": series_id,
        "file_name": parsed_doc["file_name"],
        "file_hash": parsed_doc["file_hash"],
        "type": doc_type,
        "title": title,
        "date": date,
        "language": language,
        "version": 1,
        "status": "active",
        "superseded_by": "",
    }


def resolve_series_versions(doc_metas: list[dict]) -> list[dict]:
    """Order documents sharing a series_id by date and mark older versions superseded."""
    groups: dict[str, list[dict]] = {}
    for meta in doc_metas:
        groups.setdefault(meta["series_id"], []).append(meta)

    for items in groups.values():
        items.sort(key=lambda m: (m["date"], m["file_name"]))
        latest = items[-1]
        for idx, meta in enumerate(items, start=1):
            meta["version"] = idx
            if idx < len(items):
                meta["status"] = "superseded"
                meta["superseded_by"] = latest["document_id"]
            else:
                meta["status"] = "active"
                meta["superseded_by"] = ""
    return doc_metas
