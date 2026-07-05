import fitz  # PyMuPDF

def parse_pdf(file_path: str) -> list[dict]:
    """
    Parse text page by page from a PDF file using PyMuPDF.
    Returns a list of dicts: [{'page_num': 1, 'text': '...'}]
    """
    doc = fitz.open(file_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()
        pages.append({
            "page_num": page_num + 1,
            "text": text
        })
    return pages

def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    """
    Split text into fixed-size chunks of clean text.
    """
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i+chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks
