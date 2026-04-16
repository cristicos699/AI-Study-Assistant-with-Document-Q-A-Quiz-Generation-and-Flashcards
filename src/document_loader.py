from pathlib import Path

from PyPDF2 import PdfReader

from src.utils import chunk_text, clean_extracted_text, count_words, truncate_for_processing


def save_uploaded_file(uploaded_file, upload_dir: Path) -> Path:
    """
    Save the uploaded file with a stable name for local processing.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    file_path = upload_dir / safe_name
    file_path.write_bytes(uploaded_file.getbuffer())
    return file_path


def extract_text(file_path: Path) -> str:
    """
    Route the file to the correct raw text extraction function.
    """
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return extract_text_from_txt(file_path)
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)

    raise ValueError(f"Unsupported file type: {suffix}")


def extract_text_from_txt(file_path: Path) -> str:
    """
    Read plain text files using UTF-8 with a safe fallback.
    """
    return file_path.read_text(encoding="utf-8", errors="ignore")


def extract_text_from_pdf(file_path: Path) -> str:
    """
    Extract text from PDF pages. Some PDFs may have limited text if they are image-based.
    """
    reader = PdfReader(str(file_path))
    page_text = []

    for page in reader.pages:
        page_text.append(page.extract_text() or "")

    return "\n\n".join(page_text)


def load_document(file_path: Path) -> dict:
    """
    Build a cleaned and chunked document package that is safer for local processing.
    """
    raw_text = extract_text(file_path)
    cleaned_text = clean_extracted_text(raw_text)
    processed_text, was_truncated = truncate_for_processing(cleaned_text)
    chunks = chunk_text(processed_text, max_chars=1200)

    return {
        "raw_text": raw_text,
        "text": processed_text,
        "chunks": chunks,
        "was_truncated": was_truncated,
        "char_count": len(processed_text),
        "word_count": count_words(processed_text),
        "chunk_count": len(chunks),
    }
