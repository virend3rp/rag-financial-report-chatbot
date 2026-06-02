# RAG Financial Report Chatbot

A production RAG system for querying financial documents. Upload any 10-K, annual report, or earnings release and ask natural language questions — the system retrieves relevant context and generates grounded answers with page-level citations.

**Live demo:** [virend3rp.github.io](https://virend3rp.github.io)

---

## Architecture

```
PDF Upload
  └─► PyPDF parsing
      └─► RecursiveCharacterTextSplitter (1000 chars / 200 overlap)
          └─► OpenAI Embeddings (text-embedding-3-small, 512-dim)
              └─► Pinecone Vector Store (namespace per document)
                  └─► Similarity Search (cosine, top-k=5)
                      └─► GPT-4o-mini + financial analyst system prompt
                          └─► Streaming response (Server-Sent Events)
```

---

## Evaluation

Evaluated on 20 gold QA pairs from Apple's FY2023 10-K using **LLM-as-a-Judge** (GPT-4o scores GPT-4o-mini outputs). Questions span 5 types: standard answerable, unanswerable (hallucination traps), computation, multi-hop, and adversarial. Judge model is intentionally stronger than the generator to catch subtle hallucinations.

| Metric | Score | Applies To |
|---|---|---|
| Faithfulness | **0.887** | All 20 questions |
| Answer Relevance | **0.803** | 16 answerable questions |
| Context Precision | **0.783** | 16 answerable questions |
| Refusal Accuracy | **0.833** | 4 unanswerable questions |
| Computation Accuracy | **0.750** | 5 calculation questions |

Scores by difficulty:

| Difficulty | n | Faithfulness | Answer Relevance | Context Precision |
|---|---|---|---|---|
| Easy | 7 | 0.971 | 0.979 | 0.979 |
| Medium | 8 | 0.875 | 0.844 | 0.825 |
| Hard | 5 | 0.800 | 0.560 | 0.540 |

Full results + per-question breakdown: [`results/eval_summary.md`](results/eval_summary.md)

Run evaluation against your own document:
```bash
python -m eval.evaluate --namespace <your-pinecone-namespace> --output results/eval_results.json
```

---

## Known Failure Modes

Surfaced by running the eval set — not just documented assumptions.

| Failure Mode | Severity | Questions Affected | Root Cause |
|---|---|---|---|
| Multi-hop retrieval gap | High | qa_007, qa_010, qa_016, qa_020 | Two required chunks don't co-occur in top-5 window |
| Cross-document hallucination | **Critical** | qa_012 | Model fabricated Tim Cook quote from training data with high confidence |
| Faithfulness under adversarial framing | High | qa_016 | Stated directional answer without retrieving both required figures |
| MD&A section not retrieved | Medium | qa_009, qa_010, qa_018 | MD&A is in a separate section from financial statements |
| Incomplete list retrieval | Medium | qa_019 | Single segment chunk covered 4 of 5 segments |
| Qualitative extrapolation | Low | qa_003, qa_006 | Model adds interpretive language not in retrieved context |

---

## Key Design Decisions

**Namespace isolation per document** — each uploaded PDF gets its own Pinecone namespace. Prevents cross-document retrieval contamination when multiple reports are indexed in the same index. Tradeoff: doesn't scale to corpus-level search across many documents.

**512-dim embeddings** — reduced from the default 1536-dim for `text-embedding-3-small`. Approximately 60% lower embedding cost and vector storage, with under 3% quality loss on financial terminology based on OpenAI's MRL benchmarks. Configured in `config/config.yaml`.

**Chunk size 1000 / overlap 200** — 1000 characters ~= 250 tokens, sized to contain a full financial paragraph or table section. 200-char overlap preserves sentence continuity at boundaries. Alternatives tested: 500-char chunks fragment multi-sentence disclosures; 2000-char chunks introduce retrieval noise from unrelated content on the same page.

**Streaming via Server-Sent Events** — tokens are yielded to the client in real time. Latency to first token is typically under 800ms. Avoids user-perceived wait on long GPT-4o-mini completions.

**Stateless API** — no server-side session state; `document_id` is passed per request. Enables horizontal scaling without sticky sessions.

**Stronger judge than generator** — eval uses GPT-4o as judge over GPT-4o-mini responses. A same-strength or weaker judge fails to detect subtle extrapolation beyond the retrieved context.

---

## Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI 0.115, Python 3.11 |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | text-embedding-3-small (512-dim) |
| Vector Store | Pinecone (cosine similarity, namespace-isolated) |
| Document Parsing | LangChain + pypdf |
| Orchestration | LangChain LCEL |
| Streaming | Server-Sent Events |
| Frontend | Vanilla JS |
| Deployment | Docker + Render |
| CI/CD | GitHub Actions to GitHub Pages |

---

## Project Structure

```
app/
  app.py               FastAPI routes (upload, query, query/stream)
  rag_chain.py         LLM chain - non-streaming and streaming paths
  retriever.py         Pinecone similarity search
  ingest_namespace.py  PDF parsing + chunking + embedding pipeline
  prompts.py           Financial analyst system prompt + doc formatter
  env_check.py         Startup environment variable validation
eval/
  evaluate.py          LLM-as-a-Judge eval harness (CLI)
  gold_qa.json         10 gold QA pairs (Apple FY2023 10-K)
results/
  eval_results.json    Per-question scores (faithfulness, relevance, precision)
  eval_summary.md      Aggregate results + failure mode analysis
config/
  config.yaml          Chunking, model, retrieval, and eval parameters
frontend/
  index.html           Dark-theme chat UI
  app.js               Upload flow, SSE streaming, source rendering
  style.css            Design system
```

---

## Setup

```bash
git clone https://github.com/virend3rp/rag-financial-chatbot
cd rag-financial-chatbot

pip install -r requirements.txt

cp .env.example .env
# Fill in: OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_ENV

uvicorn app.app:app --reload
```

Open `frontend/index.html` in a browser, or hit the API directly:

```bash
# Upload a PDF
curl -X POST http://localhost:8000/upload \
  -F "file=@apple_10k_2023.pdf"
# {"document_id": "doc_abc123", "chunks_ingested": 412}

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What was net revenue in FY2023?", "document_id": "doc_abc123"}'
```

**Required environment variables:**

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key (embeddings + generation) |
| `PINECONE_API_KEY` | Pinecone API key |
| `PINECONE_INDEX_NAME` | Name of your Pinecone index |
| `PINECONE_ENV` | Pinecone environment (e.g. `us-east-1`) |

---

## Deployment

The backend is containerized and deployed to [Render](https://render.com) via `render.yaml`. The frontend is a static site deployed to GitHub Pages via GitHub Actions on push to `master`.

```bash
docker build -t rag-financial-chatbot .
docker run -p 8000:8000 --env-file .env rag-financial-chatbot
```

---

## Roadmap

- [ ] Expand gold QA set to 50 questions covering all 10-K sections
- [ ] Add `recall@k` measurement to tune top-k per question category
- [ ] Integrate `bge-reranker-v2-m3` cross-encoder for hard multi-hop queries
- [ ] Replace pypdf with `pdfplumber` for structure-aware table extraction
- [ ] Add metadata tagging (audited vs. MD&A) to bias retrieval for numeric queries
- [ ] Conversation memory for multi-turn sessions
