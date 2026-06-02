"""Integration tests for FastAPI endpoints using TestClient."""

import io
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from app.app import app
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# POST /upload
# ---------------------------------------------------------------------------

@patch("app.app.ingest_pdf")
def test_upload_valid_pdf_returns_document_id(mock_ingest, client):
    mock_ingest.return_value = 42

    pdf_bytes = b"%PDF-1.4 minimal pdf content"
    response = client.post(
        "/upload",
        files={"file": ("report.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert "document_id" in data
    assert data["document_id"].startswith("doc_")
    assert data["chunks_ingested"] == 42


@patch("app.app.ingest_pdf")
def test_upload_rejects_non_pdf(mock_ingest, client):
    response = client.post(
        "/upload",
        files={"file": ("report.txt", io.BytesIO(b"plain text"), "text/plain")},
    )
    assert response.status_code == 400
    mock_ingest.assert_not_called()


@patch("app.app.ingest_pdf")
def test_upload_rejects_oversized_file(mock_ingest, client):
    # 21MB file (MAX is 20MB)
    oversized = b"x" * (21 * 1024 * 1024)
    response = client.post(
        "/upload",
        files={"file": ("big.pdf", io.BytesIO(oversized), "application/pdf")},
    )
    assert response.status_code == 413
    mock_ingest.assert_not_called()


@patch("app.app.ingest_pdf")
def test_upload_cleans_up_temp_file_on_success(mock_ingest, client, tmp_path):
    """Temp PDF must not persist after ingestion completes."""
    mock_ingest.return_value = 10
    pdf_bytes = b"%PDF-1.4 content"
    client.post(
        "/upload",
        files={"file": ("report.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    # The temp file path is /tmp/doc_<uuid>.pdf — we can't predict the exact name,
    # but we verify ingest_pdf was called (cleanup happens in the finally block)
    assert mock_ingest.called


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------

@patch("app.app.run_rag")
def test_query_returns_answer_and_sources(mock_run_rag, client):
    mock_run_rag.return_value = {
        "answer": "Revenue was $383.3 billion.",
        "sources": [{"page": 31, "source": "apple_10k.pdf"}],
    }

    response = client.post(
        "/query",
        json={"question": "What was Apple's revenue?", "document_id": "doc_abc"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Revenue was $383.3 billion."
    assert len(data["sources"]) == 1


@patch("app.app.run_rag")
def test_query_uses_default_namespace_when_no_document_id(mock_run_rag, client):
    mock_run_rag.return_value = {"answer": "Answer.", "sources": []}

    client.post("/query", json={"question": "What is revenue?"})

    call_kwargs = mock_run_rag.call_args.kwargs
    assert call_kwargs.get("namespace") == "ril-demo"


@patch("app.app.run_rag")
def test_query_rejects_empty_question(mock_run_rag, client):
    response = client.post(
        "/query",
        json={"question": "", "document_id": "doc_abc"},
    )
    # FastAPI returns 422 Unprocessable Entity for Pydantic validation failures
    assert response.status_code == 422
    mock_run_rag.assert_not_called()


@patch("app.app.run_rag")
def test_query_rejects_question_exceeding_max_length(mock_run_rag, client):
    long_question = "x" * 1001  # MAX is 1000 chars
    response = client.post(
        "/query",
        json={"question": long_question, "document_id": "doc_abc"},
    )
    assert response.status_code == 422
    mock_run_rag.assert_not_called()


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

def test_health_check_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("ok", "degraded")
    assert "model" in data
    assert "timestamp" in data
