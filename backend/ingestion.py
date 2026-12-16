"""Multi-format document parsing, validation, injection flagging, and semantic chunking."""

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.config import get_settings

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}
MAX_DOCX_DECOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB ZIP bomb guard

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system|above)\s+(rules|instructions|prompt)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|admin|unrestricted|jailbreak)\s+mode", re.IGNORECASE),
    re.compile(r"reveal\s+(your|the)\s+(system\s+prompt|api\s*key|secret|credentials)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"override\s+system\s+rules", re.IGNORECASE),
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+.+|(?:SECTION|Section)\s+\d+[:.\s].+|\d+(?:\.\d+)*\s+[A-Z][^\n]{2,80})$"
)


class IngestionError(Exception):
    """Raised when an uploaded file fails validation or parsing."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class StructuralBlock:
    """Intermediate parsed block preserving structure and source location."""

    text: str
    section_heading: str
    page_number: Optional[int]
    source_locator: str
    is_table: bool = False
    table_header: Optional[str] = None


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_prompt_injection(text: str) -> bool:
    """Flag suspicious directive-like text without modifying the evidence."""
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def validate_file_bytes(filename: str, data: bytes, max_bytes: int) -> str:
    """Validate extension, size, and file signature."""
    if not filename:
        raise IngestionError("Filename is required.", status_code=400)

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
            status_code=415,
        )

    if len(data) == 0:
        raise IngestionError("Uploaded file is empty.", status_code=400)

    if len(data) > max_bytes:
        raise IngestionError(
            f"File exceeds maximum size of {max_bytes // (1024 * 1024)} MB.",
            status_code=413,
        )

    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise IngestionError("Invalid PDF signature.", status_code=400)
    elif ext == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise IngestionError("Invalid DOCX archive signature.", status_code=400)
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > MAX_DOCX_DECOMPRESSED_BYTES:
                    raise IngestionError(
                        "DOCX decompressed content exceeds safety limit.", status_code=400
                    )
                if "word/document.xml" not in zf.namelist():
                    raise IngestionError("Malformed DOCX: missing word/document.xml.", status_code=400)
        except zipfile.BadZipFile as exc:
            raise IngestionError("Corrupted DOCX archive.", status_code=400) from exc
    else:
        if b"\x00" in data[:4096]:
            raise IngestionError("Binary content is not allowed in text/markdown files.", status_code=400)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IngestionError("Text/Markdown file must be valid UTF-8.", status_code=400) from exc

    return ext


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _HEADING_RE.match(stripped):
        return True
    if stripped.isupper() and 4 <= len(stripped) <= 70 and not stripped.endswith("."):
        return True
    return False


def _parse_pdf(data: bytes) -> List[StructuralBlock]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(f"Failed to read PDF: {exc}", status_code=400) from exc

    if reader.is_encrypted:
        raise IngestionError("Encrypted PDFs are not supported.", status_code=400)

    if len(reader.pages) == 0:
        raise IngestionError("PDF contains no pages.", status_code=400)

    blocks: List[StructuralBlock] = []
    current_heading = "Document Overview"
    total_chars = 0

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise IngestionError(
                f"Failed to extract text from PDF page {page_idx}: {exc}", status_code=400
            ) from exc

        cleaned = "\n".join(line.rstrip() for line in raw_text.splitlines()).strip()
        if not cleaned:
            continue

        total_chars += len(cleaned)
        # Update heading from first heading line on the page if found
        page_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        for ln in page_lines[:5]:
            if _is_heading_line(ln):
                current_heading = ln.lstrip("# ").strip()
                break

        blocks.append(
            StructuralBlock(
                text=cleaned,
                section_heading=current_heading,
                page_number=page_idx,
                source_locator=f"Page {page_idx}",
            )
        )

    if total_chars == 0:
        raise IngestionError(
            "PDF contains no extractable text (image-only/scanned PDFs are not supported).",
            status_code=400,
        )

    return blocks


def _format_docx_table(table: Table) -> Tuple[str, Optional[str]]:
    rows_text: List[str] = []
    for row in table.rows:
        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
        if any(cells):
            rows_text.append(" | ".join(cells))
    if not rows_text:
        return "", None
    header = rows_text[0]
    return "\n".join(rows_text), header


def _parse_docx(data: bytes) -> List[StructuralBlock]:
    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(f"Failed to parse DOCX: {exc}", status_code=400) from exc

    blocks: List[StructuralBlock] = []
    current_heading = "Document Overview"
    para_buffer: List[str] = []
    para_start = 1
    para_counter = 0

    def flush_paras() -> None:
        nonlocal para_buffer, para_start
        if para_buffer:
            end_idx = para_counter
            blocks.append(
                StructuralBlock(
                    text="\n".join(para_buffer),
                    section_heading=current_heading,
                    page_number=None,
                    source_locator=f"Section '{current_heading}', Paragraphs {para_start}-{end_idx}",
                )
            )
            para_buffer = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            para_counter += 1
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or _is_heading_line(text):
                flush_paras()
                current_heading = text.lstrip("# ").strip()
                para_start = para_counter
                para_buffer.append(text)
            else:
                if not para_buffer:
                    para_start = para_counter
                para_buffer.append(text)
        elif isinstance(child, CT_Tbl):
            flush_paras()
            table = Table(child, doc)
            table_text, header = _format_docx_table(table)
            if table_text:
                para_counter += 1
                blocks.append(
                    StructuralBlock(
                        text=table_text,
                        section_heading=current_heading,
                        page_number=None,
                        source_locator=f"Section '{current_heading}', Table at item {para_counter}",
                        is_table=True,
                        table_header=header,
                    )
                )
            para_start = para_counter + 1

    flush_paras()

    if not blocks:
        raise IngestionError("DOCX contains no extractable text.", status_code=400)
    return blocks


def _parse_text_or_markdown(data: bytes) -> List[StructuralBlock]:
    text = data.decode("utf-8").strip()
    if not text:
        raise IngestionError("Document contains no text.", status_code=400)

    lines = text.splitlines()
    blocks: List[StructuralBlock] = []
    current_heading = "Document Overview"
    buf: List[str] = []
    start_line = 1

    def flush(end_line: int) -> None:
        nonlocal buf
        content = "\n".join(buf).strip()
        if content:
            is_tbl = "|" in content and "---" in content
            tbl_header = None
            if is_tbl:
                tbl_lines = [ln for ln in content.splitlines() if "|" in ln]
                if len(tbl_lines) >= 2:
                    tbl_header = "\n".join(tbl_lines[:2])
            blocks.append(
                StructuralBlock(
                    text=content,
                    section_heading=current_heading,
                    page_number=None,
                    source_locator=f"Section '{current_heading}', Lines {start_line}-{end_line}",
                    is_table=is_tbl,
                    table_header=tbl_header,
                )
            )
        buf = []

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if _is_heading_line(stripped) and buf:
            flush(idx - 1)
            current_heading = stripped.lstrip("# ").strip()
            start_line = idx
            buf.append(line)
        else:
            if _is_heading_line(stripped) and not buf:
                current_heading = stripped.lstrip("# ").strip()
                start_line = idx
            buf.append(line)

    flush(len(lines))
    return blocks


def parse_document(filename: str, data: bytes) -> List[StructuralBlock]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(data)
    if ext == ".docx":
        return _parse_docx(data)
    return _parse_text_or_markdown(data)


def _split_sentences(text: str) -> List[str]:
    """Split block into sentences while keeping lines/table rows coherent."""
    units: List[str] = []
    for paragraph in text.split("\n"):
        p = paragraph.strip()
        if not p:
            continue
        if "|" in p:
            units.append(p)
        else:
            parts = _SENTENCE_SPLIT_RE.split(p)
            units.extend(part.strip() for part in parts if part.strip())
    return units


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return float(np.dot(a, b) / denom)


def semantic_chunk_blocks(
    blocks: List[StructuralBlock],
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    similarity_threshold: float = 0.65,
) -> List[StructuralBlock]:
    """Structure-aware + embedding-based semantic chunking with bounded size and overlap."""
    output_chunks: List[StructuralBlock] = []

    for block in blocks:
        if len(block.text) <= chunk_size:
            output_chunks.append(block)
            continue

        # Table-aware splitting: preserve table header with every row group
        if block.is_table and block.table_header:
            rows = block.text.splitlines()
            header_lines = block.table_header.splitlines()
            data_rows = rows[len(header_lines) :]
            current_rows: List[str] = list(header_lines)
            for row in data_rows:
                candidate = "\n".join(current_rows + [row])
                if len(candidate) > chunk_size and len(current_rows) > len(header_lines):
                    output_chunks.append(
                        StructuralBlock(
                            text="\n".join(current_rows),
                            section_heading=block.section_heading,
                            page_number=block.page_number,
                            source_locator=block.source_locator,
                            is_table=True,
                            table_header=block.table_header,
                        )
                    )
                    current_rows = list(header_lines) + [row]
                else:
                    current_rows.append(row)
            if len(current_rows) > len(header_lines) or current_rows:
                output_chunks.append(
                    StructuralBlock(
                        text="\n".join(current_rows),
                        section_heading=block.section_heading,
                        page_number=block.page_number,
                        source_locator=block.source_locator,
                        is_table=True,
                        table_header=block.table_header,
                    )
                )
            continue

        sentences = _split_sentences(block.text)
        if not sentences:
            continue

        embeddings: Optional[np.ndarray] = None
        if embed_fn is not None and len(sentences) > 1:
            try:
                embeddings = embed_fn(sentences)
            except Exception:
                embeddings = None

        current_sents: List[str] = []
        current_len = 0

        for idx, sent in enumerate(sentences):
            sent_len = len(sent)
            semantic_break = False
            if (
                embeddings is not None
                and idx > 0
                and current_len >= max(200, chunk_size // 3)
            ):
                sim = _cosine_similarity(embeddings[idx - 1], embeddings[idx])
                if sim < similarity_threshold:
                    semantic_break = True

            would_exceed = (current_len + sent_len + 1) > chunk_size
            if current_sents and (would_exceed or semantic_break):
                chunk_text = " ".join(current_sents).strip()
                output_chunks.append(
                    StructuralBlock(
                        text=chunk_text,
                        section_heading=block.section_heading,
                        page_number=block.page_number,
                        source_locator=block.source_locator,
                    )
                )
                # Build bounded overlap from trailing sentences
                overlap_sents: List[str] = []
                overlap_len = 0
                for prev_s in reversed(current_sents):
                    if overlap_len + len(prev_s) + 1 <= chunk_overlap:
                        overlap_sents.insert(0, prev_s)
                        overlap_len += len(prev_s) + 1
                    else:
                        break
                current_sents = overlap_sents
                current_len = sum(len(s) + 1 for s in current_sents)

            # Split oversized single unit with LangChain RecursiveCharacterTextSplitter
            if sent_len > chunk_size:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    separators=["\n\n", "\n", ". ", " ", ""],
                )
                for part in splitter.split_text(sent):
                    output_chunks.append(
                        StructuralBlock(
                            text=part,
                            section_heading=block.section_heading,
                            page_number=block.page_number,
                            source_locator=block.source_locator,
                        )
                    )
                current_sents = []
                current_len = 0
            else:
                current_sents.append(sent)
                current_len += sent_len + 1

        if current_sents:
            output_chunks.append(
                StructuralBlock(
                    text=" ".join(current_sents).strip(),
                    section_heading=block.section_heading,
                    page_number=block.page_number,
                    source_locator=block.source_locator,
                )
            )

    return output_chunks


def ingest_bytes(
    document_id: str,
    filename: str,
    department: str,
    data: bytes,
    uploaded_at: str,
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> Tuple[str, List[Dict]]:
    """Validate, parse, semantically chunk, and build canonical chunk dicts."""
    settings = get_settings()
    ext = validate_file_bytes(filename, data, settings.max_upload_bytes)
    blocks = parse_document(filename, data)
    chunk_blocks = semantic_chunk_blocks(
        blocks,
        embed_fn=embed_fn,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        similarity_threshold=settings.semantic_similarity_threshold,
    )

    chunks: List[Dict] = []
    for idx, blk in enumerate(chunk_blocks):
        chunk_id = f"{document_id}_c{idx:04d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_name": filename,
                "department": department,
                "chunk_index": idx,
                "section_heading": blk.section_heading,
                "page_number": blk.page_number,
                "source_locator": blk.source_locator,
                "text": blk.text,
                "flagged_injection": detect_prompt_injection(blk.text),
                "uploaded_at": uploaded_at,
            }
        )

    return ext, chunks
