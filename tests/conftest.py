"""
Shared pytest configuration.

KEY ISSUE: Pinecone v5's pc.Index(name) makes a real HTTP call to fetch the
index host URL at module import time. We must patch pinecone.Pinecone BEFORE
any app.* module is imported, otherwise tests fail with 401 Unauthorized.

Execution order:
  1. conftest.py runs (sets env vars + starts Pinecone patcher)
  2. pytest collects test files
  3. Test functions are called — app.* imports happen here (inside @patch contexts
     and inside test functions), by which point the patcher is already active.
"""

import os
from unittest.mock import MagicMock, patch

# ---- 1. Set fake env vars ----
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-key-for-unit-tests")
os.environ.setdefault("PINECONE_API_KEY", "fake-pinecone-key")
os.environ.setdefault("PINECONE_INDEX_NAME", "test-index")
os.environ.setdefault("PINECONE_ENV", "us-east-1")

# ---- 2. Patch Pinecone class before any app.* import ----
# Pinecone v5: Pinecone(api_key=...).Index(name) calls describe_index() over HTTP.
# Replace the whole class so no network calls escape the test process.
_pinecone_patcher = patch("pinecone.Pinecone")
_mock_pinecone_class = _pinecone_patcher.start()
_mock_pinecone_instance = MagicMock()
_mock_pinecone_class.return_value = _mock_pinecone_instance
_mock_pinecone_instance.Index.return_value = MagicMock()

# ---- 3. Fixtures (imported after env + patcher are active) ----
import pytest
from langchain_core.documents import Document


@pytest.fixture
def fake_docs():
    """Three LangChain Documents simulating Pinecone similarity search results."""
    return [
        Document(
            page_content="Apple's total net revenue in fiscal year 2023 was $383.3 billion.",
            metadata={"source": "apple_10k_2023.pdf", "page": 31},
        ),
        Document(
            page_content="Net income for fiscal year 2023 was $97,048 million.",
            metadata={"source": "apple_10k_2023.pdf", "page": 31},
        ),
        Document(
            page_content="Services net sales: $85,200 million in FY2023.",
            metadata={"source": "apple_10k_2023.pdf", "page": 33},
        ),
    ]


@pytest.fixture
def fake_docs_with_duplicate_sources():
    """Two docs share the same (source, page) key — tests deduplication logic."""
    return [
        Document(
            page_content="Revenue chunk 1.",
            metadata={"source": "apple_10k.pdf", "page": 5},
        ),
        Document(
            page_content="Revenue chunk 2 — same page.",
            metadata={"source": "apple_10k.pdf", "page": 5},
        ),
        Document(
            page_content="Different page content.",
            metadata={"source": "apple_10k.pdf", "page": 6},
        ),
    ]
