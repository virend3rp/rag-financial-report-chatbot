import os
import tempfile
import time
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator

from app.env_check import validate_env
from app.ingest_namespace import ingest_pdf
from app.logger import log
from app.rag_chain import LLM_MODEL, run_rag, run_rag_stream

# --------------------------------------------------
# Constants
# --------------------------------------------------

MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_QUESTION_LENGTH = 1000

# --------------------------------------------------
# Startup
# --------------------------------------------------

validate_env()

app = FastAPI(title="RAG PDF Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://virend3rp.github.io"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# --------------------------------------------------
# Middleware — structured request logging
# --------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000)
    log.info(
        "http_request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
        },
    )
    return response

# --------------------------------------------------
# Schemas
# --------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    document_id: str | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        if len(v) > MAX_QUESTION_LENGTH:
            raise ValueError(f"question must be {MAX_QUESTION_LENGTH} characters or fewer")
        return v

    def get_namespace(self) -> str:
        return self.document_id or "ril-demo"

# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "model": LLM_MODEL,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    content = file.file.read()
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_PDF_BYTES // (1024*1024)} MB",
        )

    document_id = f"doc_{uuid4().hex}"
    temp_path = os.path.join(tempfile.gettempdir(), f"{document_id}.pdf")

    try:
        with open(temp_path, "wb") as f:
            f.write(content)

        chunks = ingest_pdf(temp_path, namespace=document_id)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    log.info(
        "pdf_ingested",
        extra={
            "document_id": document_id,
            "pdf_filename": file.filename,
            "file_size_bytes": len(content),
            "chunks_ingested": chunks,
        },
    )

    return {"document_id": document_id, "chunks_ingested": chunks}


@app.post("/query")
def query(payload: QueryRequest):
    namespace = payload.get_namespace()
    result = run_rag(payload.question, namespace=namespace)

    log.info(
        "rag_query",
        extra={
            "question": payload.question,
            "namespace": namespace,
            "answer_length": len(result.get("answer", "")),
            "sources_count": len(result.get("sources", [])),
        },
    )

    return result


@app.post("/query/stream")
def query_stream(payload: QueryRequest):
    namespace = payload.get_namespace()

    def event_generator():
        for token in run_rag_stream(payload.question, namespace):
            yield f"data: {token}\n\n"
        yield "event: done\ndata: end\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
