"""Tests for the PDF ingestion pipeline."""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_docs(n: int = 3) -> list:
    return [
        Document(
            page_content=f"Financial content chunk {i}. Apple revenue 383 billion.",
            metadata={"source": "test.pdf", "page": i},
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@patch("app.ingest_namespace.PineconeVectorStore")
@patch("app.ingest_namespace.PyPDFLoader")
def test_ingest_pdf_returns_chunk_count(mock_loader_cls, mock_vectorstore_cls, tmp_path):
    """ingest_pdf returns the number of chunks written to Pinecone."""
    fake_docs = _make_fake_docs(4)
    mock_loader_cls.return_value.load.return_value = fake_docs
    mock_vectorstore_cls.from_documents.return_value = MagicMock()

    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"fake pdf bytes")

    from app.ingest_namespace import ingest_pdf
    count = ingest_pdf(str(pdf_path), namespace="test-ns")

    assert count > 0
    assert mock_vectorstore_cls.from_documents.called


@patch("app.ingest_namespace.PineconeVectorStore")
@patch("app.ingest_namespace.PyPDFLoader")
def test_ingest_pdf_calls_vectorstore_with_namespace(mock_loader_cls, mock_vectorstore_cls, tmp_path):
    """ingest_pdf passes the correct namespace to Pinecone."""
    mock_loader_cls.return_value.load.return_value = _make_fake_docs(2)
    mock_vectorstore_cls.from_documents.return_value = MagicMock()

    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"fake pdf bytes")

    from app.ingest_namespace import ingest_pdf
    ingest_pdf(str(pdf_path), namespace="doc_abc123")

    call_kwargs = mock_vectorstore_cls.from_documents.call_args.kwargs
    assert call_kwargs.get("namespace") == "doc_abc123"


def test_ingest_pdf_raises_for_missing_file():
    """ingest_pdf raises FileNotFoundError when the PDF path does not exist."""
    from app.ingest_namespace import ingest_pdf
    with pytest.raises(FileNotFoundError):
        ingest_pdf("/nonexistent/path/report.pdf", namespace="ns")


@patch("app.ingest_namespace.PineconeVectorStore")
@patch("app.ingest_namespace.PyPDFLoader")
def test_ingest_pdf_chunks_are_split(mock_loader_cls, mock_vectorstore_cls, tmp_path):
    """A single long document produces more chunks than the original page count."""
    long_content = "word " * 600  # 3000 chars — should split into 3+ chunks at chunk_size=1000
    mock_loader_cls.return_value.load.return_value = [
        Document(page_content=long_content, metadata={"source": "test.pdf", "page": 0})
    ]
    mock_vectorstore_cls.from_documents.return_value = MagicMock()

    pdf_path = tmp_path / "long.pdf"
    pdf_path.write_bytes(b"fake")

    from app.ingest_namespace import ingest_pdf
    count = ingest_pdf(str(pdf_path), namespace="ns")

    assert count >= 3  # 3000 chars / 1000 chunk_size = at least 3 chunks
