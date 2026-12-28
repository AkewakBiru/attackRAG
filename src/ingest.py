import sys
import json
import yaml
import hashlib
import re
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import pymupdf  # pymupdf lib
from bs4 import BeautifulSoup

from langchain_text_splitters import RecursiveCharacterTextSplitter, RecursiveJsonSplitter,\
    MarkdownHeaderTextSplitter, HTMLSemanticPreservingSplitter, Language

CODE_EXTENSIONS = {
    ".py", ".go", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".rs", ".rb", ".php", ".cs", ".swift", ".kt",
    ".scala", ".sh", ".bash", ".sql", ".sol",
    ".lua", ".pl", ".ex", ".exs", ".erl",
    ".dart", ".vue", ".css",
}

# Candidate mapping: extension -> Language enum attribute name
_EXT_TO_LANG_NAME = {
    ".py": "PYTHON",
    ".go": "GO",
    ".js": "JS",
    ".jsx": "JS",
    ".ts": "TS",
    ".tsx": "TS",
    ".java": "JAVA",
    ".c": "C",
    ".h": "C",
    ".cc": "CPP",
    ".cpp": "CPP",
    ".hpp": "CPP",
    ".rs": "RUST",
    ".rb": "RUBY",
    ".php": "PHP",
    ".cs": "CSHARP",
    ".swift": "SWIFT",
    ".kt": "KOTLIN",
    ".scala": "SCALA",
    ".sol": "SOL",
    ".lua": "LUA",
    ".pl": "PERL",
    ".ex": "ELIXIR",
    ".exs": "ELIXIR",
    ".erl": "ERLANG",
    ".vue": "HTML",
    ".css": "HTML",
    ".sh": "BASH",
    ".bash": "BASH",
    ".sql": "SQL",
    ".dart": "DART",
}

# Keep only the Language enum members actually present in your installed version
EXT_TO_LANGUAGE = {
    ext: getattr(Language, lang_name)
    for ext, lang_name in _EXT_TO_LANG_NAME.items()
    if ext in CODE_EXTENSIONS and hasattr(Language, lang_name)
}

def calculate_chunk_size(context_window: int, chunks_requested: int, prompt_overhead: int = 1200,
    answer_reserve: int = 1500, chunk_overhead: int = 50, embedding_max_tokens: Optional[int] = None,
    chars_per_token: float = 4.0) -> int:
    if context_window <= 0:
        raise ValueError("Context window must be positive.")
    if chunks_requested <= 0:
        raise ValueError("Chunks requested must be positive.")
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive.")

    reserved = prompt_overhead + answer_reserve
    available = context_window - reserved
    if available <= 0:
        raise ValueError("Prompt and answer reservations exceed context window.")

    # Account for separators, metadata and formatting around chunks.
    per_chunk_tokens = (available // chunks_requested) - chunk_overhead
    if per_chunk_tokens <= 0:
        raise ValueError("Not enough context remaining for the requested number of chunks.")
    # Embedding model is an additional constraint.
    if embedding_max_tokens is not None:
        if embedding_max_tokens <= 0:
            raise ValueError("Embedding limit must be positive.")
        per_chunk_tokens = min(per_chunk_tokens, embedding_max_tokens)
    return int(per_chunk_tokens * chars_per_token)

def generate_chunk_id(source: str, text: str) -> str:
    """Generates a deterministic 32-character chunk ID with a source prefix."""
    digest = hashlib.md5(f"{source}_{text[:64]}".encode("utf-8")).hexdigest()[:8]
    stem = Path(source).stem[:23].ljust(23, "_")
    return f"{stem}_{digest}"

def sliding_window_chunk(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Splits text by character length with overlap, respecting whitespace boundaries."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            # Snap to the nearest newline or space to avoid cutting words in half
            split_idx = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if split_idx > start + (chunk_size // 2):
                end = split_idx
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def chunk_code(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in CODE_EXTENSIONS:
        raise ValueError(f"Unsupported code extension: {ext}")

    code = path.read_text(encoding="utf-8", errors="replace")
    if ext in EXT_TO_LANGUAGE:
        lang = EXT_TO_LANGUAGE[ext]
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )
        lang_label = lang.value
    else:
        # Fallback for extensions without a dedicated Language enum (e.g., .sh, .sql, .dart)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        lang_label = ext.lstrip(".")

    chunks = splitter.create_documents(code)
    final = [{"chunk_id": generate_chunk_id(file_path.name, idx, chunk.page_content),
              "data": chunk.page_content, 
              "metadata": {
                "source_file": file_path.name,
                "headers": chunk.metadata, 
                "format": "code",
                "language": lang_label, 
                "attack_category": category
            }} for idx, chunk in enumerate(chunks)]
    return final

def _parse_md(md :str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    headers = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
        ("#####", "Header 5"),
        ("######", "Header 6"),
    ]
    # don't strip headers from the content, an alternative is to strip and later prepend the headers to the chunk
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False)
    sections = header_splitter.split_text(md)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,  # Max characters per chunk
        chunk_overlap=overlap,  # Characters of overlap between chunks
        length_function=len,
    )
    chunks = splitter.split_documents(sections)
    return chunks

def parse_markdown(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    md = file_path.read_text(encoding="utf-8", errors="ignore")
    chunks = _parse_md(md, chunk_size, overlap)
    final = [{
                "chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
                "data": chunk.page_content, 
                "metadata": {
                    "source": file_path.name,
                    "headers": chunk.metadata, 
                    "format": "markdown", 
                    "attack_category": category
                }
            } for idx, chunk in enumerate(chunks)]
    return final

# PDF Parser (Reports & Advisories: ENISA, Verizon DBIR, CISA)
def parse_pdf(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    # open the pdf and convert it to markdown
    doc = pymupdf.open(str(file_path))
    md = doc.to_markdown()

    chunks = _parse_md(md, chunk_size, overlap)
    final = [{
                "chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
                "data": chunk.page_content, 
                "metadata": {
                    "source": file_path.name,
                    "headers": chunk.metadata, 
                    "format": "pdf", 
                    "attack_category": category
                }
            } for idx, chunk in enumerate(chunks)]
    return final

def _emit_chunks(content: str, base_meta: Dict[str, Any], path: Path, max_chunk_size: int, overlap: int = 100) -> List[Dict[str, Any]]:
    content = content.strip()
    if not content:
        return []

    if len(content) <= max_chunk_size:
        return [{"chunk_id": generate_chunk_id(path.name, content), "data": content, "metadata": {**base_meta}}]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: List[Dict[str, Any]] = []
    for sub_idx, sub_text in enumerate(splitter.split_text(content)):
        meta = {**base_meta}
        out.append({"chunk_id": generate_chunk_id(path.name, sub_text), "data": sub_text, "metadata": meta})
    return out


def chunk_json(file_path: Path,category: str,max_chunk_size: int = 1200,min_chunk_size: int = 200) -> List[Dict[str, Any]]:
    data = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))

    # 1. STIX 2.1 Bundle (MITRE ATT&CK, CISA STIX JSON)
    if isinstance(data, dict) and data.get("type") == "bundle" and "objects" in data:
        return _parse_stix_bundle(data, file_path, category)

    # CISA Known Exploited Vulnerabilities (KEV) Catalog
    if isinstance(data, dict) and "catalogVersion" in data and "vulnerabilities" in data:
        return _parse_cisa_kev(data, file_path, category)

    # 2. NVD CVE 2.0 Feed
    if isinstance(data, dict) and "vulnerabilities" in data:
        print("nvid")
        return _parse_nvd_feed(data, file_path, category)

    # 3. MISP Event JSON
    if isinstance(data, dict) and "Event" in data and isinstance(data["Event"], dict):
        return _parse_misp_event(data["Event"], file_path, category)

    # 3. Fallback: generic JSON via RecursiveJsonSplitter
    return _parse_generic_json(data, file_path, category, max_chunk_size, min_chunk_size)

def _parse_cisa_kev(data: Dict[str, Any], path: Path, category: str, 
                    chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    catalog_version = data.get("catalogVersion", "")

    for entry in data.get("vulnerabilities", []):
        cve_id = entry.get("cveID", "UNKNOWN")
        vendor = entry.get("vendorProject", "")
        product = entry.get("product", "")
        name = entry.get("vulnerabilityName", "")
        desc = entry.get("shortDescription", "")
        action = entry.get("requiredAction", "")
        ransomware = entry.get("knownRansomwareCampaignUse", "Unknown")
        cwes = entry.get("cwes", [])
        notes = entry.get("notes", "")

        lines = [
            f"CISA KEV: {cve_id} — {name}",
            f"Vendor/Product: {vendor} / {product}",
            f"Date Added: {entry.get('dateAdded', '')} | Due Date: {entry.get('dueDate', '')}",
            f"Known Ransomware Campaign Use: {ransomware}",
        ]
        if cwes:
            lines.append(f"CWEs: {', '.join(cwes)}")
        if desc:
            lines.append(f"Description:\n{desc}")
        if action:
            lines.append(f"Required Action:\n{action}")
        if notes:
            lines.append(f"References:\n{notes}")

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "cisa_kev",
            "attack_category": category,
            "catalog_version": catalog_version,
            "cve_id": cve_id,
            "vendor": vendor,
            "product": product,
            "known_ransomware": ransomware,
        }
        if cwes:
            meta["cwes"] = cwes
        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks

def _parse_misp_event(event: Dict[str, Any], path: Path, category: str, 
                      chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    threat_levels = {"1": "High", "2": "Medium", "3": "Low", "4": "Undefined"}
    tags = [t.get("name", "") for t in event.get("Tag", []) if t.get("name")]
    org_name = event.get("Orgc", {}).get("name", "Unknown")

    lines = [
        f"MISP Event: {event.get('info', 'Untitled')}",
        f"Date: {event.get('date', 'Unknown')} | Threat Level: {threat_levels.get(str(event.get('threat_level_id')), 'Unknown')}",
        f"Source Org: {org_name}",
    ]
    if tags:
        lines.append(f"Tags: {', '.join(tags)}")

    # Extract IOC Attributes if present
    attributes = event.get("Attribute", [])
    if attributes:
        lines.append("\nIndicators / Attributes:")
        for attr in attributes:
            a_type = attr.get("type", "unknown")
            a_cat = attr.get("category", "")
            a_val = attr.get("value", "")
            comment = f" ({attr['comment']})" if attr.get("comment") else ""
            lines.append(f"- [{a_cat} | {a_type}] {a_val}{comment}")

    content = "\n".join(lines).strip()
    meta: Dict[str, Any] = {
        # "id": generate_chunk_id(path.name, event.get("uuid") or content),
        "source": str(path),
        "format": "misp",
        "attack_category": category,
        "misp_uuid": event.get("uuid", ""),
        "date": event.get("date", ""),
        "threat_level": threat_levels.get(str(event.get("threat_level_id")), "Unknown"),
        "org": org_name,
        "tags": tags,
    }
    return _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)


def _parse_stix_bundle(data: Dict[str, Any], path: Path, category: str, 
                       chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    # Skip noisy boilerplate types unless you specifically need them
    skip_types = {"marking-definition", "relationship"}

    for obj in data.get("objects", []):
        stix_type = obj.get("type", "unknown")
        if stix_type in skip_types:
            continue

        stix_id = obj.get("id", "")
        name = obj.get("name") or obj.get("pattern") or stix_id
        description = obj.get("description", "")

        # Extract MITRE ATT&CK ID (e.g., T1059.001) if present
        external_refs = obj.get("external_references", [])
        mitre_id = next(
            (
                ref.get("external_id")
                for ref in external_refs
                if ref.get("source_name") in {"mitre-attack", "capec"}
                and ref.get("external_id")
            ),
            None,
        )

        # Build clean, embedding-friendly text
        lines = [f"STIX Type: {stix_type}", f"Name: {name}"]
        if mitre_id:
            lines.append(f"External ID: {mitre_id}")
        if obj.get("pattern"):
            lines.append(f"Indicator Pattern: {obj['pattern']}")
        if description:
            lines.append(f"Description:\n{description}")
        if obj.get("kill_chain_phases"):
            phases = ", ".join(p.get("phase_name", "") for p in obj["kill_chain_phases"])
            lines.append(f"Kill Chain Phases: {phases}")
        if obj.get("x_mitre_platforms"):
            lines.append(f"Platforms: {', '.join(obj['x_mitre_platforms'])}")

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "stix2.1",
            "attack_category": category,
            "stix_type": stix_type,
            "stix_id": stix_id,
        }
        if mitre_id:
            meta["mitre_id"] = mitre_id
        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_nvd_feed(data: Dict[str, Any], path: Path, category: str, 
                       chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []

    for entry in data.get("vulnerabilities", []):
        cve = entry.get("cve", {})
        cve_id = cve.get("id", "UNKNOWN")

        # Grab English description
        descriptions = cve.get("descriptions", [])
        desc = next((d.get("value", "") for d in descriptions if d.get("lang") == "en"),"")

        # Extract CVSS v3.1 (fallback to v3.0 / v2)
        metrics = cve.get("metrics", {})
        cvss_score = None
        severity = None
        vector = None
        for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            metric_list = metrics.get(key)
            if metric_list:
                cvss_data = metric_list[0].get("cvssData", {})
                cvss_score = cvss_data.get("baseScore")
                severity = cvss_data.get("baseSeverity") or metric_list[0].get("baseSeverity")
                vector = cvss_data.get("vectorString")
                break

        # Extract CWE IDs
        cwes = []
        for weakness in cve.get("weaknesses", []):
            for wd in weakness.get("description", []):
                if wd.get("lang") == "en" and wd.get("value"):
                    cwes.append(wd["value"])

        # Top reference URLs (capped so references don't bloat the chunk)
        refs = [r.get("url") for r in cve.get("references", [])[:5] if r.get("url")]

        lines = [f"CVE ID: {cve_id}"]
        if cvss_score is not None:
            lines.append(f"CVSS: {cvss_score} ({severity}) | Vector: {vector}")
        if cwes:
            lines.append(f"CWEs: {', '.join(cwes)}")
        if desc:
            lines.append(f"Description:\n{desc}")
        if refs:
            lines.append("References:\n" + "\n".join(f"- {u}" for u in refs))

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "nvd_cve",
            "attack_category": category,
            "cve_id": cve_id,
        }
        if cvss_score is not None:
            meta["cvss_score"] = cvss_score
        if severity:
            meta["severity"] = severity
        if cwes:
            meta["cwes"] = cwes

        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_generic_json(data: Any, path: Path, category: str, max_chunk_size: int, min_chunk_size: int) -> List[Dict[str, Any]]:
    splitter = RecursiveJsonSplitter(max_chunk_size=max_chunk_size, min_chunk_size=min_chunk_size)
    chunks: List[Dict[str, Any]] = []
    items = data if isinstance(data, list) else [data]

    for item_idx, item in enumerate(items):
        sub_chunks = (
            splitter.split_json(json_data=item, convert_lists=True)
            if isinstance(item, dict)
            else [item]
        )
        for _, chunk_obj in enumerate(sub_chunks):
            content = json.dumps(chunk_obj, indent=2, ensure_ascii=False)
            chunks.append({
                "chunk_id": generate_chunk_id(path.name, content),
                "data": content,
                "metadata": {
                    "source": str(path),
                    "format": "json",
                    "attack_category": category,
                    "item_index": item_idx,
                },
            })
    return chunks

def parse_yaml_file(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")

    # Use safe_load_all to handle multi-document YAML files separated by ---
    docs_raw = list(yaml.safe_load_all(raw))
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []
    for doc_idx, data in enumerate(docs_raw):
        if data is None:
            continue
        base_meta = {
            "source": str(file_path),
            "format": "yaml",
            "attack_category": category,
            "yaml_doc_index": doc_idx,
        }

        # Top-level dictionary (most config/legend/rule YAML files)
        """
            advisory_metadata:
                id: "AA26-TEST-001"
                severity: "CRITICAL"
        """
        if isinstance(data, dict):
            for key, value in data.items():
                section_yaml = yaml.safe_dump({key: value}, sort_keys=False, allow_unicode=True).strip()
                meta = {**base_meta, "top_level_key": str(key)}
                if len(section_yaml) <= chunk_size:
                    chunks.append({"chunk_id": generate_chunk_id(file_path.name, section_yaml), 
                                    "data": section_yaml, "metadata": meta})
                else:
                    # If one key's subtree is oversized, split it while keeping key context
                    for sub_text in fallback_splitter.split_text(section_yaml):
                        meta = {**base_meta, "top_level_key": str(key)}
                        chunks.append({"chunk_id": generate_chunk_id(file_path.name, sub_text), 
                                       "data": sub_text, "metadata": meta})
        # Top-level list (e.g., a list of attack types or entries)
            """
            - indicator_type: "md5"
                value: "c5d712f82d5d37bb284acd4468ab3533"
            - indicator_type: "email"
                value: "rsahelp@protonmail.com"
            """
        elif isinstance(data, list):
            for item_idx, item in enumerate(data):
                item_yaml = yaml.safe_dump(item, sort_keys=False, allow_unicode=True).strip()
                meta = {**base_meta, "item_index": item_idx}
                if len(item_yaml) <= chunk_size:
                    chunks.append({"chunk_id": generate_chunk_id(file_path.name, section_yaml), 
                                "data": section_yaml, "metadata": meta})
                else:
                    for sub_text in fallback_splitter.split_text(section_yaml):
                        meta = {**base_meta, "item_index": item_idx}
                        chunks.append({"chunk_id": generate_chunk_id(file_path.name, sub_text), 
                                       "data": sub_text, "metadata": meta})
        # Scalar / unusual YAML root (not list or dict)
        else:
            chunks.append({"chunk_id": generate_chunk_id(file_path.name, str(data)), 
                           "data": str(data), "metadata": base_meta})
    return chunks

def parse_html(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    # splits using semantic boundaries defined (in this case h1 and h2)
    # if a single chunk contains chars > `max_chunk_size`, it will be split recursively until it fits within the chunk size
    semantic_splitter = HTMLSemanticPreservingSplitter(
        headers_to_split_on=[
            ("h1", "h1"),
            ("h2", "h2"),
            # ("h3", "h3"),
        ],
        preserve_links=True, # links will be converted to .md format and preserved
        max_chunk_size=chunk_size,
        chunk_overlap=overlap,
        elements_to_preserve=["table", "ul", "ol", "pre", "code"],
        denylist_tags=["script", "style", "head", "nav", "footer", "aside", "noscript"], # strip unwanted tags (noise)
    )
    chunks = semantic_splitter.split_text(text)
    final = [{
            "chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
            "data": chunk.page_content, 
            "metadata": {
                "source_file": file_path.name,
                "headers": chunk.metadata, 
                "format": "html", 
                "attack_category": category
            }
        } for idx, chunk in enumerate(chunks)]
    return final


# Main Ingestion Pipeline
def ingest_directory(data_dir: str = "data", output_path: str = "res/processed_chunks.json") -> List[Dict[str, Any]]:
    """Walks data_dir, infers attack category from subfolder name, and saves normalized chunks."""
    all_chunks: List[Dict[str, Any]] = []
    root = Path(data_dir)

    if not root.exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file():
            continue
        # Infer attack category from immediate parent folder name (e.g., data/02_ransomware/report.pdf)
        category = file_path.parent.name if file_path.parent != root else "general"
        ext = file_path.suffix.lower()

        try:
            if ext == ".pdf":
                all_chunks.extend(parse_pdf(file_path, category))
            elif ext == ".json":
                all_chunks.extend(parse_json_stix(file_path, category))
            elif ext in (".yaml", ".yml"):
                all_chunks.extend(parse_yaml_rule(file_path, category))
            elif ext in (".md", ".markdown", ".html", ".htm"):
                all_chunks.extend(parse_markdown_or_html(file_path, category))
        except Exception as e:
            print(f"[ERROR] Failed to parse {file_path}: {e}")

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"[DONE] Ingested {len(all_chunks)} chunks -> {output_path}")
    return all_chunks


if __name__ == "__main__":
    # ingest_directory(data_dir="./data", output_path="./res/processed_chunks.json")
    ingest_directory()