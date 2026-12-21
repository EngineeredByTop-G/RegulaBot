"""Local boundary for temporary policy files and plain text in HTML views."""
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory


def extract_policy(data, load_chunks, limit=30):
    """Release temporary files on success and on any extraction error."""
    with TemporaryDirectory(prefix="policy-") as folder:
        path = Path(folder) / "policy.pdf"
        path.write_bytes(data)
        chunks = load_chunks(str(path))
        text = "\n\n".join(c.page_content for c in chunks[:limit]).strip()
        if not text:
            raise ValueError("No readable policy text")
        return text, len(chunks) > limit


def display_text(value):
    return escape(str(value), quote=True)
