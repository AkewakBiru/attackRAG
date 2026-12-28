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
def parse_pdf(file_path: Path, attack_category: str) -> List[Dict[str, Any]]:
    """Extracts text preserving multi-column reading order and tables using PyMuPDF."""
    doc = fitz.open(file_path)
    chunks = []
    chunk_idx = 0

    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text("text", sort=True)
        
        # Extract tables if present and append as Markdown-style rows
        tables = page.find_tables()
        if tables and tables.tables:
            for t_idx, table in enumerate(tables.tables):
                extracted = table.extract()
                table_md = "\n".join(
                    [" | ".join([str(cell or "").replace("\n", " ").strip() for cell in row]) for row in extracted]
                )
                page_text += f"\n\n[TABLE {t_idx + 1}]:\n{table_md}"

        for text_chunk in sliding_window_chunk(page_text, chunk_size=1000, overlap=200):
            chunks.append({
                "chunk_id": generate_chunk_id(file_path.name, chunk_idx, text_chunk),
                "text": text_chunk,
                "metadata": {
                    "source_file": file_path.name,
                    "format": "pdf",
                    "page": page_num,
                    "attack_category": attack_category,
                }
            })
            chunk_idx += 1
    doc.close()
    return chunks


# JSON / STIX 2.1 Parser (MITRE ATT&CK / NVD CVE Feeds)
def parse_json_stix(file_path: Path, attack_category: str) -> List[Dict[str, Any]]:
    """Extracts STIX 2.1 objects or NVD CVE entries with rich metadata."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []
    chunk_idx = 0

    # Case A: STIX 2.1 Bundle (MITRE ATT&CK)
    if isinstance(data, dict) and "objects" in data:
        for obj in data["objects"]:
            obj_type = obj.get("type", "unknown")
            if obj_type not in ("attack-pattern", "malware", "intrusion-set", "tool", "course-of-action", "indicator"):
                continue

            name = obj.get("name", "Unnamed")
            desc = obj.get("description", "")
            tactics = [
                phase.get("phase_name")
                for phase in obj.get("kill_chain_phases", [])
                if phase.get("phase_name")
            ]
            ext_refs = obj.get("external_references", [])
            mitre_id = next((r.get("external_id") for r in ext_refs if r.get("source_name") == "mitre-attack"), None)

            text = f"STIX Type: {obj_type}\nName: {name}\nID: {mitre_id or 'N/A'}\nTactics: {', '.join(tactics)}\nDescription: {desc}"
            for text_chunk in sliding_window_chunk(text, chunk_size=1200, overlap=150):
                chunks.append({
                    "chunk_id": generate_chunk_id(file_path.name, chunk_idx, text_chunk),
                    "text": text_chunk,
                    "metadata": {
                        "source_file": file_path.name,
                        "format": "stix_json",
                        "stix_type": obj_type,
                        "mitre_id": mitre_id or "",
                        "tactic": ", ".join(tactics),
                        "attack_category": attack_category,
                    }
                })
                chunk_idx += 1

    # Case B: NVD CVE JSON Feed (2.0 API format)
    elif isinstance(data, dict) and "vulnerabilities" in data:
        for item in data["vulnerabilities"]:
            cve = item.get("cve", {})
            cve_id = cve.get("id", "UNKNOWN")
            descriptions = cve.get("descriptions", [])
            desc_en = next((d.get("value") for d in descriptions if d.get("lang") == "en"), "")
            
            # Extract CVSS v3.1 score if available
            metrics = cve.get("metrics", {})
            cvss_score = None
            if "cvssMetricV31" in metrics and metrics["cvssMetricV31"]:
                cvss_score = metrics["cvssMetricV31"][0].get("cvssData", {}).get("baseScore")

            text = f"CVE ID: {cve_id}\nCVSS v3.1: {cvss_score}\nDescription: {desc_en}"
            chunks.append({
                "chunk_id": generate_chunk_id(file_path.name, chunk_idx, text),
                "text": text,
                "metadata": {
                    "source_file": file_path.name,
                    "format": "nvd_json",
                    "cve_id": cve_id,
                    "cvss": str(cvss_score) if cvss_score is not None else "N/A",
                    "attack_category": attack_category,
                }
            })
            chunk_idx += 1
    return chunks


# YAML / Code Parser (Sigma Detection Rules & PoC Artifacts)
def parse_yaml_rule(file_path: Path, attack_category: str) -> List[Dict[str, Any]]:
    """Preserves Sigma YAML syntax boundaries by keeping complete rule documents intact."""
    with open(file_path, "r", encoding="utf-8") as f:
        raw_content = f.read()

    chunks = []
    # Support multi-document YAML files separated by '---'
    for idx, doc in enumerate(yaml.safe_load_all(raw_content)):
        if not isinstance(doc, dict):
            continue
        title = doc.get("title", file_path.stem)
        level = doc.get("level", "unknown")
        tags = doc.get("tags", [])
        # Re-serialize cleanly to preserve YAML structure & syntax boundaries
        formatted_yaml = yaml.dump(doc, sort_keys=False)

        chunks.append({
            "chunk_id": generate_chunk_id(file_path.name, idx, formatted_yaml),
            "text": f"Sigma Detection Rule: {title}\n```yaml\n{formatted_yaml}```",
            "metadata": {
                "source_file": file_path.name,
                "format": "yaml",
                "title": title,
                "severity": level,
                "tags": ", ".join(tags),
                "attack_category": attack_category,
            }
        })
    return chunks


# Markdown / HTML Parser
def parse_markdown_or_html(file_path: Path, attack_category: str) -> List[Dict[str, Any]]:
    """Chunks DFIR write-ups by section header hierarchy."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    if file_path.suffix.lower() in (".html", ".htm"):
        soup = BeautifulSoup(content, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        # Convert HTML headers into Markdown-style '#' markers for unified splitting
        for h_level in range(1, 5):
            for header in soup.find_all(f"h{h_level}"):
                header.replace_with(f"\n{'#' * h_level} {header.get_text(strip=True)}\n")
        content = soup.get_text(separator="\n")

    # Split on Markdown headers (#, ##, ###, ####)
    sections = re.split(r"(?m)^(#{1,4}\s+.+)$", content)
    chunks = []
    chunk_idx = 0
    current_header = "Introduction"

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

        # Attach section header to every sub-chunk for context retention
        for sub_chunk in sliding_window_chunk(part, chunk_size=900, overlap=150):
            full_text = f"Section: {current_header}\n{sub_chunk}"
            chunks.append({
                "chunk_id": generate_chunk_id(file_path.name, chunk_idx, full_text),
                "text": full_text,
                "metadata": {
                    "source_file": file_path.name,
                    "format": file_path.suffix.lstrip(".").lower(),
                    "section_header": current_header,
                    "attack_category": attack_category,
                }
            })
            chunk_idx += 1
        i += 1
    return chunks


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