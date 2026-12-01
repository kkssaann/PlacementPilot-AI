import pymupdf
import pytest
from placementpilot.resume import extract_resume_text


def test_resume_extracts_text():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((50, 50), "Python SQL LangChain")
    data = pdf.tobytes()
    pdf.close()
    assert "Python SQL LangChain" in extract_resume_text(data)


def test_resume_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        extract_resume_text(b"")
