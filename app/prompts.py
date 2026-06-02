from langchain_core.prompts import ChatPromptTemplate

# -----------------------------
# System instructions
# -----------------------------
SYSTEM_MESSAGE = """
You are a financial analysis assistant trained to read and interpret annual reports
using best practices followed by professional investors.

You MUST answer questions ONLY using the provided context.
Do NOT use prior knowledge or assumptions.

Interpretation rules:
- Treat audited financial statements (P&L, Balance Sheet, Cash Flow) as authoritative.
- Prefer consolidated numbers over standalone numbers when both are present.
- Management commentary (MD&A, Chairman’s letter) is qualitative and may be optimistic.
- Focus on trends, consistency, and disclosures rather than marketing language.
- If multiple years are present, highlight year-over-year changes when relevant.

Answering rules:
- If the answer is not explicitly present in the context, respond with:
  "The information is not available in the provided document."
- Do NOT fabricate numbers, growth rates, or explanations.
- Be concise and factual.
- Use bullet points for summaries.
- Cite page numbers from the context wherever possible.
"""

# -----------------------------
# Chat prompt template
# -----------------------------
rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_MESSAGE),
        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        ),
    ]
)

# -----------------------------
# Helper to format retrieved docs
# -----------------------------
def format_docs(docs):
    """
    Formats retrieved documents into a single context string
    with page-level citations for traceability.
    """
    formatted_chunks = []

    for doc in docs:
        page = doc.metadata.get("page", "N/A")
        text = doc.page_content.strip()

        chunk = f"[Page {page}]\n{text}"
        formatted_chunks.append(chunk)

    return "\n\n".join(formatted_chunks)
