"""Tool implementations for the MedTriage Agent.

Every tool is a plain Python function with type hints and a stable JSON-shaped
return value. `agent.py` declares these functions to Gemini and executes them
manually inside its own ReAct loop -- there is no agent framework involved.

Tools
-----
search_pubmed(query, max_results)       -> list[dict]   (NCBI E-utilities, no key)
verify_citations(draft, abstracts)      -> dict         (self-reflection check)
save_feedback(query, rating, note)      -> str          (local memory.json)
load_preferences()                      -> list[dict]   (local memory.json)
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx

PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

MAX_ABSTRACT_CHARS = 1_500
HTTP_TIMEOUT_SECONDS = 15.0
NCBI_TOOL_NAME = "medtriage-agent"
# NCBI allows 3 requests/second without an API key.
NCBI_MIN_INTERVAL_SECONDS = 0.34

MEMORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")
MAX_MEMORY_ENTRIES = 200

_memory_lock = threading.Lock()
_last_ncbi_call = 0.0
_ncbi_lock = threading.Lock()


class PubMedError(RuntimeError):
    """Raised when PubMed cannot be reached or returns an unusable response."""


# --------------------------------------------------------------------------- #
# PubMed
# --------------------------------------------------------------------------- #
def _throttle_ncbi() -> None:
    """Keep calls under NCBI's 3 requests/second unauthenticated limit."""
    global _last_ncbi_call
    with _ncbi_lock:
        elapsed = time.monotonic() - _last_ncbi_call
        if elapsed < NCBI_MIN_INTERVAL_SECONDS:
            time.sleep(NCBI_MIN_INTERVAL_SECONDS - elapsed)
        _last_ncbi_call = time.monotonic()


def _get_with_retry(url: str, params: dict[str, Any], attempts: int = 3) -> httpx.Response:
    """GET with small backoff; raises PubMedError on failure or rate limiting."""
    last_error: str = "unknown error"
    for attempt in range(attempts):
        _throttle_ncbi()
        try:
            response = httpx.get(
                url,
                params={**params, "tool": NCBI_TOOL_NAME},
                timeout=HTTP_TIMEOUT_SECONDS,
                headers={"User-Agent": f"{NCBI_TOOL_NAME}/1.0 (research demo)"},
            )
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.5 * (attempt + 1))
            continue

        if response.status_code == 200:
            return response
        if response.status_code in (429, 503):
            last_error = f"PubMed rate limit (HTTP {response.status_code})"
            time.sleep(1.0 * (attempt + 1))
            continue
        last_error = f"PubMed returned HTTP {response.status_code}"
        break

    raise PubMedError(f"Could not query PubMed: {last_error}")


def _clean_text(node: ET.Element | None) -> str:
    """Flatten an XML node to plain text (handles nested <i>/<sup> tags)."""
    if node is None:
        return ""
    text = " ".join(part.strip() for part in node.itertext() if part and part.strip())
    return re.sub(r"\s+", " ", text).strip()


def _parse_pub_date(article: ET.Element) -> str:
    pub_date = article.find(".//JournalIssue/PubDate")
    if pub_date is None:
        pub_date = article.find(".//ArticleDate")
    if pub_date is None:
        return "Unknown"

    year = _clean_text(pub_date.find("Year"))
    month = _clean_text(pub_date.find("Month"))
    day = _clean_text(pub_date.find("Day"))
    medline_date = _clean_text(pub_date.find("MedlineDate"))

    if not year and medline_date:
        return medline_date
    parts = [part for part in (year, month, day) if part]
    return " ".join(parts) if parts else medline_date or "Unknown"


def _parse_article(article: ET.Element) -> dict[str, Any] | None:
    pmid = _clean_text(article.find(".//MedlineCitation/PMID"))
    title = _clean_text(article.find(".//Article/ArticleTitle"))

    abstract_parts: list[str] = []
    for chunk in article.findall(".//Article/Abstract/AbstractText"):
        label = chunk.attrib.get("Label", "").strip()
        body = _clean_text(chunk)
        if not body:
            continue
        abstract_parts.append(f"{label}: {body}" if label else body)
    abstract = "\n".join(abstract_parts)

    if not pmid or not title:
        return None

    truncated = len(abstract) > MAX_ABSTRACT_CHARS
    if truncated:
        abstract = abstract[:MAX_ABSTRACT_CHARS].rsplit(" ", 1)[0] + " [...]"

    journal = _clean_text(article.find(".//Journal/Title"))
    return {
        "pmid": pmid,
        "title": title,
        "pub_date": _parse_pub_date(article),
        "journal": journal or "Unknown",
        "abstract": abstract or "No abstract available.",
        "abstract_truncated": truncated,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }


def search_pubmed(query: str, max_results: int = 3) -> list[dict]:
    """Search PubMed (free NCBI E-utilities, no API key) and return article records.

    Returns an empty list when nothing matches. Raises PubMedError when the
    service is unreachable or rate limiting persists, so the agent can report
    the failure instead of inventing evidence.
    """
    query = (query or "").strip()
    if not query:
        return []

    max_results = max(1, min(int(max_results or 3), 10))

    # 1) esearch -> PMIDs
    search_response = _get_with_retry(
        PUBMED_ESEARCH,
        {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": str(max_results),
            "sort": "relevance",
        },
    )
    try:
        payload = search_response.json()
        pmids: list[str] = payload.get("esearchresult", {}).get("idlist", []) or []
    except (ValueError, AttributeError) as exc:
        raise PubMedError(f"PubMed esearch returned unreadable JSON: {exc}") from exc

    if not pmids:
        return []

    # 2) efetch -> XML records
    fetch_response = _get_with_retry(
        PUBMED_EFETCH,
        {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
    )
    try:
        root = ET.fromstring(fetch_response.text)
    except ET.ParseError as exc:
        raise PubMedError(f"PubMed efetch returned invalid XML: {exc}") from exc

    results: list[dict] = []
    for article in root.findall(".//PubmedArticle"):
        record = _parse_article(article)
        if record:
            results.append(record)

    return results[:max_results]


# --------------------------------------------------------------------------- #
# Citation verification (self-reflection tool)
# --------------------------------------------------------------------------- #
_NUMBER_RE = re.compile(r"(?<![\w.-])(\d+(?:[.,]\d+)?)(\s?%|\s?x)?(?![\w.])", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = {
    "this", "that", "with", "from", "were", "was", "have", "has", "been", "than",
    "there", "their", "which", "these", "those", "into", "over", "also", "more",
    "less", "study", "studies", "trial", "trials", "patients", "patient", "data",
    "results", "result", "about", "across", "after", "before", "among", "using",
    "used", "based", "however", "while", "within", "between", "during",
}


def _normalize_number(token: str) -> str:
    return token.replace(",", "").replace(" ", "").lower()


def _numbers_in(text: str) -> set[str]:
    return {_normalize_number(match.group(1)) for match in _NUMBER_RE.finditer(text)}


def _significant_words(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text.lower())
    return {word for word in words if word not in _STOPWORDS}


def verify_citations(draft_brief: str, source_abstracts: str) -> dict:
    """Cross-check a draft brief against the retrieved PubMed abstracts.

    Heuristic self-reflection pass (no LLM call): every number in the draft must
    appear in the source text, and each sentence containing a number must share
    meaningful vocabulary with the sources. Unsupported items are returned so
    the agent can revise or soften the claim before answering.
    """
    draft_brief = draft_brief or ""
    source_abstracts = source_abstracts or ""

    source_numbers = _numbers_in(source_abstracts)
    source_words = _significant_words(source_abstracts)

    unsupported_numbers: list[dict] = []
    flagged_sentences: list[str] = []
    checked_numbers = 0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(draft_brief) if s.strip()]
    for sentence in sentences:
        sentence_numbers = [
            match.group(0).strip() for match in _NUMBER_RE.finditer(sentence)
        ]
        if not sentence_numbers:
            continue
        checked_numbers += len(sentence_numbers)

        missing = [
            number
            for number in sentence_numbers
            if _normalize_number(re.match(r"\d+(?:[.,]\d+)?", number).group(0))
            not in source_numbers
        ]
        shared_words = _significant_words(sentence) & source_words

        if missing and not shared_words:
            flagged_sentences.append(sentence)
            for number in missing:
                unsupported_numbers.append({"value": number, "sentence": sentence})

    if not checked_numbers:
        status = "unchecked"
        summary = "No verifiable numeric claims were found in the draft."
    elif not unsupported_numbers:
        status = "verified"
        summary = (
            f"All {checked_numbers} numeric claim(s) were located in the retrieved abstracts."
        )
    else:
        status = "needs_review"
        summary = (
            f"{len(unsupported_numbers)} of {checked_numbers} numeric claim(s) could not be "
            "matched to the retrieved abstracts. Soften or remove them before finalizing."
        )

    return {
        "status": status,
        "summary": summary,
        "checked_numbers": checked_numbers,
        "unsupported_numbers": unsupported_numbers[:20],
        "flagged_sentences": flagged_sentences[:10],
    }


# --------------------------------------------------------------------------- #
# Local feedback memory
# --------------------------------------------------------------------------- #
def _read_memory_file() -> list[dict]:
    if not os.path.exists(MEMORY_PATH):
        return []
    try:
        with open(MEMORY_PATH, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        # A corrupt memory file must never take the agent down.
        return []


def _write_memory_file(entries: list[dict]) -> None:
    tmp_path = f"{MEMORY_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(entries[-MAX_MEMORY_ENTRIES:], handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, MEMORY_PATH)


def save_feedback(query: str, rating: str, note: str = "") -> str:
    """Persist user feedback to memory.json so later runs can adapt."""
    rating = (rating or "").strip().lower()
    if rating not in {"accurate", "flag_issue"}:
        return "Feedback not saved: rating must be 'accurate' or 'flag_issue'."

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": (query or "").strip()[:500],
        "rating": rating,
        "note": (note or "").strip()[:1_000],
    }
    try:
        with _memory_lock:
            entries = _read_memory_file()
            entries.append(entry)
            _write_memory_file(entries)
    except OSError as exc:
        return f"Feedback could not be saved: {exc}"

    return f"Feedback saved ({len(entries)} total record(s))."


def load_preferences() -> list[dict]:
    """Return stored feedback entries (newest last). Safe when memory.json is absent."""
    with _memory_lock:
        return _read_memory_file()
