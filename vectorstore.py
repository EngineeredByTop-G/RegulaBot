"""
vectorstore.py — Embedding and Indexing
RegulaBot | AI-Powered Regulatory Compliance Gap Analyser

Responsibilities:
  - Send each chunk to OpenAI embeddings API (text-embedding-3-small, 1536 dims)
  - Store resulting vectors in a FAISS IndexFlatL2 index
  - Save index to disk as indexes/<regulation_name>/ directory
  - Load existing indexes from disk without rebuilding
  - Support incremental addition of new documents

Usage:
  from vectorstore import build_index, load_index, search_index

  # Build and save (once per regulation)
  build_index(chunks, regulation_name="gdpr")

  # Load and search
  index, docs = load_index("gdpr")
  results = search_index(query, index, docs, top_k=5)
"""

import json
import logging
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)

INDEXES_DIR     = Path(__file__).parent / "indexes"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMS  = 1536
BATCH_SIZE      = 100   # chunks per API call — stays within rate limits


def build_index(
    chunks: list[Document],
    regulation_name: str,
    indexes_dir: Path = INDEXES_DIR,
) -> tuple[faiss.IndexFlatL2, list[Document]]:
    """
    Embed all chunks and build a FAISS index. Saves to disk automatically.

    Args:
        chunks:          List of Document objects from ingestion.py
        regulation_name: Short name used for the index folder (e.g. "gdpr")
        indexes_dir:     Root directory for storing indexes

    Returns:
        (faiss_index, chunks) — the built index and original docs
    """
    client = _get_openai_client()

    print(f"  Embedding {len(chunks)} chunks for '{regulation_name}'...")

    # -- Embed in batches -------------------------------------------------
    all_embeddings: list[list[float]] = []

    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start : batch_start + BATCH_SIZE]
        texts = [c.page_content for c in batch]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )

        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

        progress = min(batch_start + BATCH_SIZE, len(chunks))
        print(f"    Embedded {progress}/{len(chunks)} chunks...", end="\r")

    print(f"    Embedded {len(chunks)}/{len(chunks)} chunks. Done.          ")

    # -- Build FAISS index ------------------------------------------------
    vectors = np.array(all_embeddings, dtype="float32")
    index   = faiss.IndexFlatL2(EMBEDDING_DIMS)
    index.add(vectors)

    logger.info(
        "Built FAISS index for '%s': %d vectors, %d dims",
        regulation_name, index.ntotal, EMBEDDING_DIMS,
    )

    # -- Save to disk -----------------------------------------------------
    _save_index(index, chunks, regulation_name, indexes_dir)

    return index, chunks


def load_index(
    regulation_name: str,
    indexes_dir: Path = INDEXES_DIR,
) -> tuple[faiss.IndexFlatL2, list[Document]]:
    """
    Load a previously built FAISS index from disk.

    Args:
        regulation_name: Name used when building the index
        indexes_dir:     Root directory where indexes are stored

    Returns:
        (faiss_index, chunks)

    Raises:
        FileNotFoundError if the index does not exist
    """
    index_dir = indexes_dir / regulation_name

    if not index_dir.exists():
        raise FileNotFoundError(
            f"No index found for '{regulation_name}'. "
            f"Run build_index() first or check the indexes/ folder."
        )

    # Load FAISS index
    index_path = index_dir / "index.faiss"
    index = faiss.read_index(str(index_path))

    # Load document chunks
    docs_path = index_dir / "docs.pkl"
    with open(docs_path, "rb") as f:
        chunks: list[Document] = pickle.load(f)

    logger.info(
        "Loaded index '%s': %d vectors, %d chunks",
        regulation_name, index.ntotal, len(chunks),
    )

    return index, chunks


def search_index(
    query: str,
    index: faiss.IndexFlatL2,
    chunks: list[Document],
    top_k: int = 5,
) -> list[Document]:
    """
    Embed the query and retrieve the top-k most semantically similar chunks.

    Args:
        query:  Natural language query string
        index:  Loaded FAISS index
        chunks: Corresponding Document list
        top_k:  Number of results to return

    Returns:
        List of top-k most relevant Document chunks
    """
    client = _get_openai_client()

    # Embed the query using the same model
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query],
    )
    query_vector = np.array([response.data[0].embedding], dtype="float32")

    # Search the FAISS index
    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            results.append(chunks[idx])

    logger.debug("Search returned %d results for query: %s...", len(results), query[:60])
    return results


def index_exists(regulation_name: str, indexes_dir: Path = INDEXES_DIR) -> bool:
    """Return True if a built index exists on disk for this regulation."""
    return (indexes_dir / regulation_name / "index.faiss").exists()


def list_available_indexes(indexes_dir: Path = INDEXES_DIR) -> list[str]:
    """Return names of all regulations that have been indexed."""
    if not indexes_dir.exists():
        return []
    return [
        d.name for d in indexes_dir.iterdir()
        if d.is_dir() and (d / "index.faiss").exists()
    ]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save_index(
    index: faiss.IndexFlatL2,
    chunks: list[Document],
    regulation_name: str,
    indexes_dir: Path,
) -> None:
    """Persist FAISS index and document chunks to disk."""
    index_dir = indexes_dir / regulation_name
    index_dir.mkdir(parents=True, exist_ok=True)

    # Save FAISS index
    faiss.write_index(index, str(index_dir / "index.faiss"))

    # Save document chunks
    with open(index_dir / "docs.pkl", "wb") as f:
        pickle.dump(chunks, f)

    # Save metadata
    meta = {
        "regulation":    regulation_name,
        "total_chunks":  len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "dimensions":    EMBEDDING_DIMS,
    }
    with open(index_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Saved index for '%s' to %s", regulation_name, index_dir)
    print(f"  Index saved to: {index_dir}")


def _get_openai_client() -> OpenAI:
    """Return an OpenAI client using the API key from .env."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found. "
            "Create a .env file with: OPENAI_API_KEY=sk-your-key-here"
        )
    return OpenAI(api_key=api_key)


# ---------------------------------------------------------------------------
# Standalone test — run: python vectorstore.py <regulation_name>
# Requires a pre-chunked PDF in regulations/ folder
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from ingestion import load_and_chunk

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    reg_name = sys.argv[1] if len(sys.argv) > 1 else "pci_dss_v4"
    pdf_path = Path("regulations") / f"{reg_name}.pdf"

    if not pdf_path.exists():
        print(f"PDF not found: {pdf_path}")
        print(f"Place your PDF at: {pdf_path.resolve()}")
        sys.exit(1)

    print(f"\nBuilding index for: {reg_name}")
    print("-" * 60)

    chunks = load_and_chunk(pdf_path)
    index, _ = build_index(chunks, regulation_name=reg_name)

    print(f"\nIndex built: {index.ntotal} vectors")
    print(f"\nTest search: 'minimum TLS version requirements'")
    print("-" * 60)

    results = search_index("minimum TLS version requirements", index, chunks, top_k=3)
    for i, doc in enumerate(results, 1):
        print(f"\nResult {i} (page {doc.metadata['page']}, source: {doc.metadata['source']}):")
        print(f"  {doc.page_content[:250]}...")
