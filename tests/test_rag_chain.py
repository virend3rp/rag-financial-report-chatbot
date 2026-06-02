"""Tests for the RAG chain — retrieval, generation, and source formatting."""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# run_rag — non-streaming path
# ---------------------------------------------------------------------------

@patch("app.rag_chain.generation_chain")
@patch("app.rag_chain.retrieve_documents")
def test_run_rag_returns_answer_and_sources(mock_retrieve, mock_chain, fake_docs):
    mock_retrieve.return_value = fake_docs
    mock_chain.invoke.return_value = "Apple's net revenue was $383.3 billion."

    from app.rag_chain import run_rag
    result = run_rag("What was Apple's revenue?", namespace="test-ns")

    assert "answer" in result
    assert "sources" in result
    assert result["answer"] == "Apple's net revenue was $383.3 billion."
    assert len(result["sources"]) > 0


@patch("app.rag_chain.retrieve_documents")
def test_run_rag_returns_not_available_when_no_docs(mock_retrieve):
    mock_retrieve.return_value = []

    from app.rag_chain import run_rag
    result = run_rag("What was the revenue?", namespace="empty-ns")

    assert result["answer"] == "The information is not available in the provided document."
    assert result["sources"] == []


@patch("app.rag_chain.generation_chain")
@patch("app.rag_chain.retrieve_documents")
def test_run_rag_deduplicates_sources(mock_retrieve, mock_chain, fake_docs_with_duplicate_sources):
    """Sources with the same (source, page) key appear only once."""
    mock_retrieve.return_value = fake_docs_with_duplicate_sources
    mock_chain.invoke.return_value = "Some answer."

    from app.rag_chain import run_rag
    result = run_rag("question", namespace="ns")

    # Two docs share page 5 — should collapse to one source entry
    pages = [s["page"] for s in result["sources"]]
    assert pages.count(5) == 1
    assert len(result["sources"]) == 2  # page 5 (deduplicated) + page 6


@patch("app.rag_chain.generation_chain")
@patch("app.rag_chain.retrieve_documents")
def test_run_rag_sources_contain_page_and_source(mock_retrieve, mock_chain, fake_docs):
    mock_retrieve.return_value = fake_docs
    mock_chain.invoke.return_value = "Answer."

    from app.rag_chain import run_rag
    result = run_rag("question", namespace="ns")

    for source in result["sources"]:
        assert "page" in source
        assert "source" in source


@patch("app.rag_chain.generation_chain")
@patch("app.rag_chain.retrieve_documents")
def test_run_rag_uses_provided_namespace(mock_retrieve, mock_chain, fake_docs):
    mock_retrieve.return_value = fake_docs
    mock_chain.invoke.return_value = "Answer."

    from app.rag_chain import run_rag
    run_rag("question", namespace="doc_xyz789")

    args, kwargs = mock_retrieve.call_args
    assert args[0] == "question"
    assert kwargs.get("namespace") == "doc_xyz789"


# ---------------------------------------------------------------------------
# format_docs helper
# ---------------------------------------------------------------------------

def test_format_docs_includes_page_citations():
    from app.prompts import format_docs
    from langchain_core.documents import Document

    docs = [
        Document(page_content="Revenue was $100B.", metadata={"page": 5}),
        Document(page_content="Net income was $20B.", metadata={"page": 8}),
    ]
    formatted = format_docs(docs)

    assert "[Page 5]" in formatted
    assert "[Page 8]" in formatted
    assert "Revenue was $100B." in formatted


def test_format_docs_handles_missing_page_metadata():
    from app.prompts import format_docs
    from langchain_core.documents import Document

    docs = [Document(page_content="Some content.", metadata={})]
    formatted = format_docs(docs)

    assert "[Page N/A]" in formatted
    assert "Some content." in formatted
