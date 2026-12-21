"""Document parsers. Each turns a file into an ordered list of `Block`s that
keep page number and structure (heading / text / table)."""
from __future__ import annotations

import io
import re
import statistics
from dataclasses import dataclass
from typing import Callable, Literal

BlockKind = Literal["heading", "text", "table"]


@dataclass
class Block:
    text: str
    kind: BlockKind = "text"
    page: int | None = None


@dataclass
class ParsedDocument:
    blocks: list[Block]
    page_count: int


class UnsupportedDocument(ValueError):
    pass


def _row_text(cells: list) -> str:
    return " | ".join("" if c is None else str(c).strip().replace("\n", " ") for c in cells)


def _table_text(rows: list[list]) -> str:
    """Renders a table one row per line. With a header row, each line is
    self-describing ('column: value; ...') like CSV rows, so a row keeps its
    meaning when retrieved or fact-checked on its own."""
    rows = [["" if c is None else str(c).strip().replace("\n", " ") for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) >= 2 and all(rows[0]) and len(set(rows[0])) == len(rows[0]):
        return "\n".join(
            "; ".join(f"{h}: {v}" for h, v in zip(rows[0], row) if v) for row in rows[1:])
    return "\n".join(_row_text(r) for r in rows)


def looks_like_heading(line: str) -> bool:
    """Heuristic for plain-text headings: markdown, numbered, or short Title/UPPER case."""
    line = line.strip()
    if not line or len(line) > 90 or "\n" in line:
        return False
    if line.startswith("#"):
        return True
    if line[-1] in ".,;:!?" and not re.match(r"^\d+(\.\d+)*\.?\s", line):
        return False
    tokens = line.split()
    if len(tokens) > 12:
        return False
    if re.match(r"^(\d+(\.\d+)*\.?|[IVXLC]+\.|(section|chapter|article|part)\s+\w+[:.]?)\s+\S", line, re.I):
        return True
    letters = [c for c in line if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) >= 3:
        return True
    significant = [t for t in tokens if t[0].isalpha() and len(t) > 3]
    return bool(significant) and len(tokens) <= 8 and all(t[0].isupper() for t in significant)


# ------------------------------------------------------------------------ PDF
def parse_pdf(data: bytes) -> ParsedDocument:
    import pymupdf as fitz

    blocks: list[Block] = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
        for page_index, page in enumerate(pdf, start=1):
            # Tables first, so their cells are not also emitted as loose text.
            table_rects = []
            try:
                for table in page.find_tables().tables:
                    rows = [r for r in table.extract() if any(c not in (None, "") for c in r)]
                    if len(rows) >= 2:
                        table_rects.append(fitz.Rect(table.bbox))
                        blocks.append(Block(_table_text(rows), "table", page_index))
            except Exception:  # table detection is best-effort
                table_rects = []

            raw = page.get_text("dict", sort=True)["blocks"]
            sizes = [
                span["size"]
                for b in raw if b.get("type") == 0
                for line in b["lines"] for span in line["spans"] if span["text"].strip()
            ]
            body_size = statistics.median(sizes) if sizes else 0
            for b in raw:
                if b.get("type") != 0:
                    continue
                if any(fitz.Rect(b["bbox"]).intersects(r) for r in table_rects):
                    continue
                spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
                text = "\n".join(
                    "".join(s["text"] for s in line["spans"]).strip() for line in b["lines"]
                ).strip()
                if not text or not spans:
                    continue
                size = max(s["size"] for s in spans)
                bold = all(s["flags"] & 16 for s in spans)
                single_line = "\n" not in text and len(text) <= 120
                is_heading = single_line and (
                    (body_size and size >= body_size * 1.15)
                    or (bold and len(text.split()) <= 12)
                    or looks_like_heading(text)
                )
                blocks.append(Block(text, "heading" if is_heading else "text", page_index))
    return ParsedDocument(blocks, page_count)


# ----------------------------------------------------------------------- DOCX
def parse_docx(data: bytes) -> ParsedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(data))
    blocks: list[Block] = []
    # Walk the body in order so tables stay where they appear. DOCX has no
    # fixed pagination, so page numbers are not available.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            is_heading = style.startswith(("heading", "title"))
            blocks.append(Block(text, "heading" if is_heading else "text"))
        elif tag == "tbl":
            table = Table(child, document)
            text = _table_text([[c.text for c in row.cells] for row in table.rows])
            if text:
                blocks.append(Block(text, "table"))
    return ParsedDocument(blocks, page_count=0)


# ------------------------------------------------------------------------ TXT
def parse_txt(data: bytes) -> ParsedDocument:
    text = _decode(data)
    blocks: list[Block] = []
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        # A heading line directly followed by its body in the same paragraph.
        if len(lines) > 1 and looks_like_heading(lines[0]):
            blocks.append(Block(lines[0].lstrip("# ").strip(), "heading"))
            blocks.append(Block("\n".join(lines[1:]).strip(), "text"))
        elif looks_like_heading(para):
            blocks.append(Block(para.lstrip("# ").strip(), "heading"))
        else:
            blocks.append(Block(para, "text"))
    return ParsedDocument(blocks, page_count=0)


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ CSV / XLSX
def _frame_blocks(frame, page: int | None, title: str | None) -> list[Block]:
    """One self-describing line per row ('column: value; ...') so a row stays
    meaningful when it is retrieved without its header."""
    blocks: list[Block] = []
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    if frame.empty:
        return blocks
    if title:
        blocks.append(Block(title, "heading", page))
    columns = [str(c).strip() for c in frame.columns]
    lines = []
    for row in frame.itertuples(index=False):
        cells = [
            f"{col}: {_cell(value)}" for col, value in zip(columns, row) if _cell(value) != ""
        ]
        if cells:
            lines.append("; ".join(cells))
    if lines:
        blocks.append(Block("\n".join(lines), "table", page))
    return blocks


def _cell(value) -> str:
    import pandas as pd

    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def parse_csv(data: bytes) -> ParsedDocument:
    import pandas as pd

    frame = pd.read_csv(io.StringIO(_decode(data)), sep=None, engine="python")
    return ParsedDocument(_frame_blocks(frame, None, None), page_count=0)


def parse_xlsx(data: bytes) -> ParsedDocument:
    import pandas as pd

    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
    blocks: list[Block] = []
    for index, (name, frame) in enumerate(sheets.items(), start=1):
        blocks.extend(_frame_blocks(frame, index, f"Sheet: {name}"))
    return ParsedDocument(blocks, page_count=len(sheets))


PARSERS: dict[str, Callable[[bytes], ParsedDocument]] = {
    "pdf": parse_pdf,
    "docx": parse_docx,
    "txt": parse_txt,
    "csv": parse_csv,
    "xlsx": parse_xlsx,
}


def parse_document(data: bytes, doc_type: str) -> ParsedDocument:
    parser = PARSERS.get(doc_type.lower())
    if parser is None:
        raise UnsupportedDocument(f"No parser for document type '{doc_type}'")
    return parser(data)
