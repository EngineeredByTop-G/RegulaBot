"""
ingestion.py — Document Processing
RegulaBot | AI-Powered Regulatory Compliance Gap Analyser

Responsibilities:
  - Read PDF files using PyPDF2
  - Extract raw text page by page
  - Chunk text using LangChain RecursiveCharacterTextSplitter
    (chunk_size=500, chunk_overlap=50)
  - Return list of LangChain Document objects with metadata:
    source filename, page number, chunk index

Usage:
  from ingestion import load_and_chunk
  chunks = load_and_chunk("regulations/gdpr.pdf")
"""

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)

# Chunking parameters — per spec
CHUNK_SIZE    = 500   # tokens (characters used as proxy — close enough for embeddings)
CHUNK_OVERLAP = 50


def load_and_chunk(pdf_path: str | Path) -> list[Document]:
    """
    Load a PDF and return a list of LangChain Document chunks.

    Each Document has:
        page_content — the chunk text
        metadata     — {source, page, chunk_index}

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of Document objects ready for embedding
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info("Loading PDF: %s", pdf_path.name)

    # -- Extract raw text page by page ------------------------------------
    raw_pages = _extract_pages(pdf_path)
    logger.info("Extracted %d pages from %s", len(raw_pages), pdf_path.name)

    # -- Chunk each page's text -------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    chunk_index = 0

    for page_num, page_text in raw_pages:
        if not page_text.strip():
            continue

        page_chunks = splitter.split_text(page_text)

        for chunk_text in page_chunks:
            if not chunk_text.strip():
                continue
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "source":      pdf_path.name,
                    "page":        page_num,
                    "chunk_index": chunk_index,
                },
            )
            all_chunks.append(doc)
            chunk_index += 1

    logger.info(
        "Produced %d chunks from %s (avg %.0f chars/chunk)",
        len(all_chunks),
        pdf_path.name,
        sum(len(c.page_content) for c in all_chunks) / max(len(all_chunks), 1),
    )

    return all_chunks


def load_regulations_folder(folder: str | Path = "regulations") -> dict[str, list[Document]]:
    """
    Load and chunk all PDFs in the regulations/ folder.

    Returns:
        Dict mapping filename stem → list of Document chunks
        e.g. {"gdpr": [...], "pci_dss_v4": [...]}
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Regulations folder not found: {folder}")

    pdf_files = list(folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {folder}")

    result = {}
    for pdf_file in sorted(pdf_files):
        try:
            chunks = load_and_chunk(pdf_file)
            result[pdf_file.stem] = chunks
            print(f"  [OK] {pdf_file.name} — {len(chunks)} chunks")
        except Exception as exc:
            logger.error("Failed to process %s: %s", pdf_file.name, exc)
            print(f"  [ERROR] {pdf_file.name} — {exc}")

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """
    Extract text from each page of a PDF.
    Returns list of (page_number, text) tuples (1-indexed).
    """
    pages = []
    try:
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
                pages.append((page_num, text))
            except Exception as exc:
                logger.warning("Could not extract page %d: %s", page_num, exc)
                pages.append((page_num, ""))
    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF {pdf_path}: {exc}") from exc

    return pages


# ---------------------------------------------------------------------------
# Standalone test — run: python ingestion.py <path_to_pdf>
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python ingestion.py <path_to_pdf>")
        print("Example: python ingestion.py regulations/pci_dss_v4.pdf")
        sys.exit(1)

    pdf = sys.argv[1]
    print(f"\nLoading: {pdf}")
    print("-" * 60)

    chunks = load_and_chunk(pdf)

    print(f"\nTotal chunks: {len(chunks)}")
    print(f"\nFirst 3 chunks:\n")
    for i, chunk in enumerate(chunks[:3]):
        print(f"  --- Chunk {i+1} (page {chunk.metadata['page']}) ---")
        print(f"  {chunk.page_content[:300]}")
        print()
