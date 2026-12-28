
import json

import pymupdf
import pytest

from src.document_processor import extract_pdf, save_extraction


def create_test_pdf(path):
    """Create a small PDF with two pages for testing."""

    document = pymupdf.open()

    first_page = document.new_page()
    first_page.insert_text(
        (72, 72),
        "CampusSage AI document processing test."
    )

    second_page = document.new_page()
    second_page.insert_text(
        (72, 72),
        "Machine Learning is a subset of Artificial Intelligence."
    )

    document.save(path)
    document.close()


def test_extract_pdf_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    assert result["document"]["total_pages"] == 2
    assert result["extraction"]["status"] == "completed"
    assert result["extraction"]["pages_with_text"] == 2

    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][1]["page_number"] == 2

    assert "CampusSage AI" in result["pages"][0]["text"]
    assert "Machine Learning" in result["pages"][1]["text"]


def test_extract_pdf_detects_empty_pages(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"

    document = pymupdf.open()
    document.new_page()
    document.new_page()
    document.save(pdf_path)
    document.close()

    result = extract_pdf(pdf_path)

    assert result["document"]["total_pages"] == 2
    assert result["extraction"]["empty_pages"] == 2
    assert result["extraction"]["status"] == "no_extractable_text"


def test_extract_pdf_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_pdf("missing_document.pdf")


def test_extract_pdf_rejects_non_pdf(tmp_path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF"):
        extract_pdf(text_file)


def test_save_extraction_creates_json(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    output_path = tmp_path / "processed" / "result.json"
    saved_path = save_extraction(result, output_path)

    assert saved_path.exists()

    with saved_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    assert saved_data["document"]["total_pages"] == 2
    assert len(saved_data["pages"]) == 2
