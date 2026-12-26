"""Temporary Module 2 dev fixture builder.

Parses the four formats currently in `AttackRAG/` (JSON, YAML, HTML, PDF) into
`Chunk` objects bounded to <= 400 tokens (safely under `BAAI/bge-base-en-v1.5`'s
512-token limit) with 50-token overlap.

NOTE: Member 1 owns the production `src/ingest.py`. This script only exists so
Module 2 (`src/indexer.py` and `src/retriever.py`) can be developed and
benchmarked independently while chunk sizes and ingestion are finalized.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pymupdf
import yaml
from bs4 import BeautifulSoup
from transformers import AutoTokenizer

from src.models import Chunk, save_chunks_jsonl

_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)
_SKIP_FILES = {"report-scaffold.html"}


def extract_cves(text: str) -> list[str]:
    return sorted({m.group(0).upper() for m in _CVE_RE.finditer(text)})


class TokenChunker:
    """Split long passages using the embedding model's exact tokenizer."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        max_tokens: int = 400,
        overlap_tokens: int = 50,
    ) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def split(self, text: str) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        encoded = self.tokenizer(
            cleaned,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets: list[tuple[int, int]] = encoded["offset_mapping"]
        if len(offsets) <= self.max_tokens:
            return [cleaned]

        step = max(1, self.max_tokens - self.overlap_tokens)
        windows: list[str] = []
        for start in range(0, len(offsets), step):
            end = min(start + self.max_tokens, len(offsets))
            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]
            # Snap to whitespace boundaries so we don't slice words or CVE IDs in half.
            if char_start > 0 and not cleaned[char_start - 1].isspace():
                prev_space = cleaned.rfind(" ", 0, char_start)
                if prev_space != -1 and char_start - prev_space < 40:
                    char_start = prev_space + 1
            if char_end < len(cleaned) and not cleaned[char_end].isspace():
                next_space = cleaned.find(" ", char_end)
                if next_space != -1 and next_space - char_end < 40:
                    char_end = next_space
            piece = cleaned[char_start:char_end].strip()
            if piece:
                windows.append(piece)
            if end >= len(offsets):
                break
        return windows


def _make_chunks(
    prefix_id: str,
    text: str,
    metadata: dict[str, Any],
    chunker: TokenChunker,
) -> list[Chunk]:
    parts = chunker.split(text)
    out: list[Chunk] = []
    for idx, part in enumerate(parts):
        meta = dict(metadata)
        meta["part_index"] = idx
        meta["part_total"] = len(parts)
        meta["cves"] = sorted(set(meta.get("cves", [])) | set(extract_cves(part)))
        cid = f"{prefix_id}#p{idx}" if len(parts) > 1 else prefix_id
        out.append(Chunk(chunk_id=cid, text=part, metadata=meta))
    return out


def parse_json_file(path: Path, chunker: TokenChunker) -> list[Chunk]:
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []

    # CISA KEV catalog
    if "vulnerabilities" in data and isinstance(data["vulnerabilities"], list):
        for vuln in data["vulnerabilities"]:
            cve_id = vuln.get("cveID", "UNKNOWN")
            cwes = ", ".join(vuln.get("cwes", []))
            text = (
                f"CISA KEV {cve_id} | Vendor: {vuln.get('vendorProject', '')} | "
                f"Product: {vuln.get('product', '')} | "
                f"Vulnerability: {vuln.get('vulnerabilityName', '')}. "
                f"Added: {vuln.get('dateAdded', '')}, Due: {vuln.get('dueDate', '')}. "
                f"Known Ransomware Use: {vuln.get('knownRansomwareCampaignUse', '')}. "
                f"CWEs: {cwes}. "
                f"Description: {vuln.get('shortDescription', '')} "
                f"Required Action: {vuln.get('requiredAction', '')}"
            )
            meta = {
                "source_file": path.name,
                "source_format": "json",
                "feed_type": "cisa_kev",
                "title": vuln.get("vulnerabilityName", cve_id),
                "date": vuln.get("dateAdded", ""),
                "vendor": vuln.get("vendorProject", ""),
                "product": vuln.get("product", ""),
                "cves": [cve_id] if cve_id != "UNKNOWN" else [],
                "category": "edge-zero-day",
            }
            chunks.extend(_make_chunks(f"kev:{cve_id}", text, meta, chunker))
        return chunks

    # MISP threat intel event JSON
    if "Event" in data and isinstance(data["Event"], dict):
        event = data["Event"]
        uuid = event.get("uuid", path.stem)
        info = event.get("info", "")
        date = event.get("date", "")
        org = (event.get("Orgc") or {}).get("name", "")
        tags = [t.get("name", "") for t in event.get("Tag", []) if t.get("name")]

        attrs_lines: list[str] = []
        for attr in event.get("Attribute", []):
            atype = attr.get("type", "")
            aval = attr.get("value", "")
            acomment = attr.get("comment", "")
            line = f"{atype}: {aval}"
            if acomment:
                line += f" ({acomment})"
            attrs_lines.append(line)

        text = (
            f"MISP Threat Intel Event ({uuid}) | Org: {org} | Date: {date}. "
            f"Title: {info}. "
            f"Tags: {'; '.join(tags)}. "
            f"Attributes: {' | '.join(attrs_lines)}"
        )
        meta = {
            "source_file": path.name,
            "source_format": "json",
            "feed_type": "misp_event",
            "title": info,
            "date": date,
            "cves": extract_cves(text),
            "category": "threat-intel",
        }
        chunks.extend(_make_chunks(f"misp:{uuid[:12]}", text, meta, chunker))
        return chunks

    return chunks


def parse_yaml_file(path: Path, chunker: TokenChunker) -> list[Chunk]:
    raw_text = path.read_text(encoding="utf-8")
    docs = [d for d in yaml.safe_load_all(raw_text) if d is not None]
    chunks: list[Chunk] = []

    for doc_idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            continue

        # Aggregated recent-breaches.yaml
        if "recent_breaches" in doc and isinstance(doc["recent_breaches"], list):
            for idx, entry in enumerate(doc["recent_breaches"]):
                text = (
                    f"Recent Breach: {entry.get('source_name', '')} | "
                    f"Category: {entry.get('category', '')} | "
                    f"Date of Breach: {entry.get('date_of_breach', '')} | "
                    f"Malware: {entry.get('malware', '')}. "
                    f"Notes: {entry.get('notes', '')} "
                    f"Source: {entry.get('source_url', '')}"
                )
                meta = {
                    "source_file": path.name,
                    "source_format": "yaml",
                    "feed_type": "recent_breach",
                    "title": entry.get("source_name", ""),
                    "date": str(entry.get("date_of_breach", "")),
                    "category": str(entry.get("category", "")),
                    "cves": list(entry.get("cve") or []),
                }
                chunks.extend(
                    _make_chunks(f"yaml:recent_breach_{idx:03d}", text, meta, chunker)
                )
            continue

        # Sigma detection rule
        if "detection" in doc and "logsource" in doc:
            title = str(doc.get("title", path.stem))
            desc = str(doc.get("description", ""))
            tags = ", ".join(str(t) for t in (doc.get("tags") or []))
            detection_yaml = yaml.safe_dump(doc.get("detection", {}), sort_keys=False)
            text = (
                f"Sigma Detection Rule: {title} | Author: {doc.get('author', '')} | "
                f"Date: {doc.get('date', '')} | Status: {doc.get('status', '')}. "
                f"Tags: {tags}. Description: {desc} "
                f"Logsource: {doc.get('logsource', {})}. "
                f"Detection: {detection_yaml}"
            )
            meta = {
                "source_file": path.name,
                "source_format": "yaml",
                "feed_type": "sigma_rule",
                "title": title,
                "date": str(doc.get("date", "")),
                "category": "detection-rule",
                "cves": extract_cves(text),
            }
            chunks.extend(
                _make_chunks(f"sigma:{path.stem}:{doc_idx}", text, meta, chunker)
            )
            continue

        # Individual incident YAML
        title = str(doc.get("source_name", path.stem))
        parts = [f"{k}: {v}" for k, v in doc.items() if v not in (None, "", [])]
        text = f"Cyber Incident Record ({path.stem}) | " + " | ".join(parts)
        meta = {
            "source_file": path.name,
            "source_format": "yaml",
            "feed_type": "incident_yaml",
            "title": title,
            "date": str(doc.get("date_of_breach", "")),
            "category": str(doc.get("category", "")),
            "cves": list(doc.get("cve") or []),
        }
        chunks.extend(_make_chunks(f"yaml:{path.stem}", text, meta, chunker))

    return chunks


def parse_html_file(path: Path, chunker: TokenChunker) -> list[Chunk]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "svg", "noscript"]):
        tag.decompose()

    doc_title = soup.title.get_text(" ", strip=True) if soup.title else path.stem
    container = soup.find("main") or soup.find("article") or soup.body or soup

    # Convert HTML headings to Markdown-style markers so CISA/IC3/Cloudflare/DFIR
    # pages split cleanly by heading hierarchy (matching src/ingest.py).
    for h_level in range(1, 5):
        for header in container.find_all(f"h{h_level}"):
            header_text = header.get_text(" ", strip=True)
            if header_text:
                header.replace_with(f"\n{'#' * h_level} {header_text}\n")

    raw_text = container.get_text(separator="\n")
    sections = re.split(r"(?m)^(#{1,4}\s+.+)$", raw_text)

    chunks: list[Chunk] = []
    current_header = doc_title
    sec_idx = 0
    i = 0
    while i < len(sections):
        part = sections[i].strip()
        if not part:
            i += 1
            continue
        if re.match(r"^#{1,4}\s+", part):
            current_header = part.lstrip("#").strip()
            i += 1
            continue
        if len(part) < 60:
            i += 1
            continue
        prefixed = f"Incident Report: {doc_title} | Section: {current_header}. {part}"
        meta = {
            "source_file": path.name,
            "source_format": "html",
            "feed_type": "dfir_html",
            "title": doc_title,
            "section_header": current_header,
            "date": "2026" if "2026" in path.name or "26-" in path.name else "2025",
            "category": "incident-analysis",
            "cves": extract_cves(prefixed),
        }
        chunks.extend(
            _make_chunks(f"html:{path.stem}:s{sec_idx:02d}", prefixed, meta, chunker)
        )
        sec_idx += 1
        i += 1
    return chunks


def parse_markdown_file(path: Path, chunker: TokenChunker) -> list[Chunk]:
    content = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^(#{1,4}\s+.+)$", content)
    chunks: list[Chunk] = []
    current_header = path.stem
    doc_title = path.stem
    sec_idx = 0

    i = 0
    while i < len(sections):
        part = sections[i].strip()
        if not part:
            i += 1
            continue
        if re.match(r"^#{1,4}\s+", part):
            heading = part.lstrip("#").strip()
            if part.startswith("# ") and doc_title == path.stem:
                doc_title = heading
            current_header = heading
            i += 1
            continue
        if len(part) < 40:
            i += 1
            continue
        prefixed = f"Document: {doc_title} | Section: {current_header}. {part}"
        meta = {
            "source_file": path.name,
            "source_format": "md",
            "feed_type": "markdown_doc",
            "title": doc_title,
            "section_header": current_header,
            "date": "2026" if "2026" in path.name else "2025",
            "category": "technical-guidance",
            "cves": extract_cves(prefixed),
        }
        chunks.extend(
            _make_chunks(f"md:{path.stem}:s{sec_idx:02d}", prefixed, meta, chunker)
        )
        sec_idx += 1
        i += 1
    return chunks


def parse_pdf_file(path: Path, chunker: TokenChunker) -> list[Chunk]:
    chunks: list[Chunk] = []
    doc = pymupdf.open(path)
    try:
        for page_num in range(len(doc)):
            page_text = doc[page_num].get_text("text").strip()
            if len(page_text) < 80:
                continue
            prefixed = f"Report: {path.stem} (Page {page_num + 1}). {page_text}"
            meta = {
                "source_file": path.name,
                "source_format": "pdf",
                "feed_type": "threat_report_pdf",
                "title": path.stem,
                "page": page_num + 1,
                "date": "2026" if "2026" in path.name else "2025",
                "category": "threat-report",
                "cves": extract_cves(prefixed),
            }
            chunks.extend(
                _make_chunks(f"pdf:{path.stem}:pg{page_num + 1:03d}", prefixed, meta, chunker)
            )
    finally:
        doc.close()
    return chunks


def build_corpus_chunks(
    data_dir: Path,
    *,
    model_name: str = "BAAI/bge-base-en-v1.5",
    max_tokens: int = 400,
    overlap_tokens: int = 50,
    include_pdfs: bool = True,
) -> list[Chunk]:
    chunker = TokenChunker(
        model_name=model_name,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    all_chunks: list[Chunk] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name in _SKIP_FILES or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in (".json", ".yaml", ".yml", ".html", ".htm", ".md", ".markdown", ".pdf"):
            continue
        # Skip generated benchmark JSON files inside data/.
        if path.name.startswith("benchmark_"):
            continue

        attack_category = path.parent.name if path.parent != data_dir else "general"
        parsed: list[Chunk] = []
        if suffix == ".json":
            parsed = parse_json_file(path, chunker)
        elif suffix in (".yaml", ".yml"):
            parsed = parse_yaml_file(path, chunker)
        elif suffix in (".html", ".htm"):
            parsed = parse_html_file(path, chunker)
        elif suffix in (".md", ".markdown"):
            parsed = parse_markdown_file(path, chunker)
        elif suffix == ".pdf" and include_pdfs:
            parsed = parse_pdf_file(path, chunker)

        for chunk in parsed:
            chunk.metadata["attack_category"] = attack_category
            chunk.metadata.setdefault("format", chunk.metadata.get("source_format", suffix.lstrip(".")))
        all_chunks.extend(parsed)
    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build dev chunks from data/ bounded to BGE's 512-token limit."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/dev_chunks.jsonl"))
    parser.add_argument("--model", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--overlap-tokens", type=int, default=50)
    parser.add_argument("--skip-pdfs", action="store_true")
    args = parser.parse_args()

    chunks = build_corpus_chunks(
        args.data_dir,
        model_name=args.model,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        include_pdfs=not args.skip_pdfs,
    )
    save_chunks_jsonl(chunks, args.output)

    by_format: dict[str, int] = {}
    for c in chunks:
        fmt = c.metadata.get("source_format", "unknown")
        by_format[fmt] = by_format.get(fmt, 0) + 1

    print(f"Saved {len(chunks)} chunks -> {args.output}")
    for fmt, count in sorted(by_format.items()):
        print(f"  {fmt:>5}: {count}")


if __name__ == "__main__":
    main()
