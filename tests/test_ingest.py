import json

import docx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scripts.ingest import Skip, build_body


def make_pdf(path, text: str | None, title: str | None = None) -> None:
    """One-page PDF with a line of Helvetica text, or a blank page (like a scan without a text layer)."""
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    if text is not None:
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        fonts = DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    if title:
        writer.add_metadata({"/Title": title})
    writer.write(path)


def test_markdown(tmp_path):
    (tmp_path / "guide.md").write_text("# Travel guide\n\nBook early.", encoding="utf-8")
    body = build_body(tmp_path / "guide.md", tmp_path)
    assert body == {
        "text": "# Travel guide\n\nBook early.",
        "source": "guide.md",
        "metadata": {"title": "Travel guide"},
    }


def test_json_and_unsupported(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"text": "x", "source": "a"}), encoding="utf-8")
    assert build_body(tmp_path / "a.json", tmp_path) == {"text": "x", "source": "a"}
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    assert build_body(tmp_path / "image.png", tmp_path) is None


def test_pdf(tmp_path):
    (tmp_path / "forms").mkdir()
    make_pdf(tmp_path / "forms" / "expense.pdf", "Use form XK-4471 for a lost laptop.", title="Expense forms")
    body = build_body(tmp_path / "forms" / "expense.pdf", tmp_path)
    assert body["source"] == "forms/expense.pdf"
    assert "Use form XK-4471 for a lost laptop." in body["text"]
    assert body["metadata"] == {"title": "Expense forms"}

    make_pdf(tmp_path / "untitled.pdf", "Some text.")
    assert build_body(tmp_path / "untitled.pdf", tmp_path)["metadata"] == {"title": "untitled"}


def test_scanned_pdf_is_skipped(tmp_path):
    make_pdf(tmp_path / "scan.pdf", None)
    with pytest.raises(Skip, match="OCR"):
        build_body(tmp_path / "scan.pdf", tmp_path)


def test_broken_pdf_is_an_error(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="cannot read PDF"):
        build_body(tmp_path / "broken.pdf", tmp_path)


def test_docx(tmp_path):
    document = docx.Document()
    document.add_heading("Yıllık İzin Politikası", level=1)
    document.add_paragraph("Çalışanlar yılda 20 gün izin alır.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Kıdem", "Gün"
    document.add_paragraph("Son paragraf.")
    document.save(tmp_path / "izin.docx")

    body = build_body(tmp_path / "izin.docx", tmp_path)
    assert (
        body["text"] == "Yıllık İzin Politikası\n\nÇalışanlar yılda 20 gün izin alır.\n\nKıdem | Gün\n\nSon paragraf."
    )
    assert body["metadata"] == {"title": "Yıllık İzin Politikası"}  # no core title: first heading

    document.core_properties.title = "Leave policy"
    document.save(tmp_path / "titled.docx")
    assert build_body(tmp_path / "titled.docx", tmp_path)["metadata"] == {"title": "Leave policy"}

    plain = docx.Document()
    plain.add_paragraph("Just text.")
    plain.save(tmp_path / "notes.docx")
    assert build_body(tmp_path / "notes.docx", tmp_path)["metadata"] == {"title": "notes"}


def test_empty_docx_is_skipped(tmp_path):
    docx.Document().save(tmp_path / "empty.docx")
    with pytest.raises(Skip, match="no extractable text"):
        build_body(tmp_path / "empty.docx", tmp_path)
