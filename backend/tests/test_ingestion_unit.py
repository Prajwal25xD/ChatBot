from app.core.text import extract_numbers, split_sentences
from app.ingestion.chunking import chunk_blocks
from app.ingestion.cleaning import clean_blocks, clean_text
from app.ingestion.parsers import Block, parse_document


def test_split_sentences_respects_abbreviations():
    text = "Dr. Rao approved it. The limit is 3.5 kg, e.g. for arms. Is that all? Yes."
    assert split_sentences(text) == [
        "Dr. Rao approved it.", "The limit is 3.5 kg, e.g. for arms.", "Is that all?", "Yes.",
    ]


def test_extract_numbers_canonicalises():
    assert extract_numbers("costs $1,500.00 or 15% of 24 days") == {"1500", "15", "24"}
    assert "30" in extract_numbers("within thirty days", include_words=True)


def test_clean_text_normalises_noise():
    assert clean_text("ﬁrst   line\n\nwith “quotes”\u00a0and hy-\nphen") == 'first line with "quotes" and hyphen'


def test_clean_blocks_drops_page_numbers_and_running_headers():
    blocks = []
    for page in (1, 2, 3):
        blocks += [Block("ACME Confidential", "text", page), Block(f"Body text {page}.", "text", page),
                   Block(f"Page {page} of 3", "text", page)]
    texts = [b.text for b in clean_blocks(blocks)]
    assert texts == ["Body text 1.", "Body text 2.", "Body text 3."]


def test_chunking_respects_size_overlap_and_sections():
    sentence = "The quick brown fox jumps over the lazy dog today. "  # 10 words
    blocks = [
        Block("Section One", "heading", 1), Block(sentence * 12, "text", 1),
        Block("Section Two", "heading", 2), Block(sentence * 5, "text", 2),
    ]
    chunks = chunk_blocks(blocks, chunk_size=50, chunk_overlap=10)
    assert all(c.token_count <= 50 for c in chunks)
    one = [c for c in chunks if c.section_heading == "Section One"]
    two = [c for c in chunks if c.section_heading == "Section Two"]
    assert len(one) == 3 and len(two) == 1
    assert two[0].page_number == 2
    # Overlap: consecutive chunks of a section share a sentence; sections do not.
    assert one[1].content.startswith(one[0].content.split(". ")[-1][:20])
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # Every sentence is intact (no mid-sentence cuts).
    assert all(c.content.endswith("today.") for c in chunks)


def test_chunk_hash_is_stable_and_content_sensitive():
    a = chunk_blocks([Block("H", "heading"), Block("Alpha beta gamma.", "text")])
    b = chunk_blocks([Block("H", "heading"), Block("Alpha beta gamma.", "text")])
    c = chunk_blocks([Block("H", "heading"), Block("Alpha beta delta.", "text")])
    assert a[0].content_hash == b[0].content_hash != c[0].content_hash


def test_table_rows_are_never_split_or_mixed_with_prose():
    rows = "\n".join(f"sku: A{i}; price: {i * 10}" for i in range(30))
    chunks = chunk_blocks([Block("Intro sentence here.", "text"), Block(rows, "table")], 40, 10)
    table_chunks = [c for c in chunks if c.metadata["is_table"]]
    assert table_chunks and all(
        line.startswith("sku:") for c in table_chunks for line in c.content.split("\n")
    )
    assert sum(len(c.content.split("\n")) for c in table_chunks) == 30


def test_parsers_extract_structure(sample_docs):
    pdf = parse_document((sample_docs / "employee_handbook.pdf").read_bytes(), "pdf")
    assert pdf.page_count == 3
    headings = [b.text for b in pdf.blocks if b.kind == "heading"]
    assert "2. Annual Leave" in headings and "7. Learning Budget" in headings
    assert any(b.page == 2 and "10 days of paid sick leave" in b.text.replace("\n", " ") for b in pdf.blocks)
    assert any(b.kind == "table" and "Title: Director; Annual Bonus Target: 18%" in b.text for b in pdf.blocks)

    docx = parse_document((sample_docs / "it_security_policy.docx").read_bytes(), "docx")
    assert [b.text for b in docx.blocks if b.kind == "heading"][1] == "Password Requirements"
    assert any(b.kind == "table" and "Data Class: Restricted; Examples: Payroll, credentials; Retention: 10 years" in b.text for b in docx.blocks)

    csv = parse_document((sample_docs / "product_catalog.csv").read_bytes(), "csv")
    assert "sku: MR-20; product: Courier Bot XL" in csv.blocks[0].text
    assert "max_payload_kg: 120" in csv.blocks[0].text

    xlsx = parse_document((sample_docs / "support_plans.xlsx").read_bytes(), "xlsx")
    assert xlsx.page_count == 2
    assert any("Plan: Premium; Monthly Price USD: 1299" in b.text for b in xlsx.blocks)

    txt = parse_document((sample_docs / "remote_work_policy_2023.txt").read_bytes(), "txt")
    assert "Eligibility" in [b.text for b in txt.blocks if b.kind == "heading"]
