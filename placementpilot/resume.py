"""Local PDF text extraction. Scanned PDFs require an OCR feature later."""
import pymupdf

MAX_PDF_BYTES = 8 * 1024 * 1024  # 8 MB


def extract_resume_text(pdf_bytes: bytes) -> str:
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("Please upload a PDF under 8 MB.")

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if len(pdf) > 10:
            raise ValueError("For now, please upload a PDF with 10 pages or fewer.")
        return "\n".join(page.get_text() for page in pdf).strip()
