import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Pinecone as PineconeVectorStore

# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

CHUNK_SIZE = config["chunking"]["chunk_size"]
CHUNK_OVERLAP = config["chunking"]["chunk_overlap"]

EMBEDDING_MODEL = config["models"]["embedding_model"]
EMBEDDING_DIMENSIONS = config["models"]["embedding_dimensions"]

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

if not PINECONE_API_KEY or not PINECONE_INDEX_NAME:
    raise EnvironmentError("Missing Pinecone environment variables")

# Pinecone v3 client
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    dimensions=EMBEDDING_DIMENSIONS,
)

# --------------------------------------------------
# Ingestion
# --------------------------------------------------

def ingest_pdf(pdf_path: str, namespace: str) -> int:
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(documents)

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index=index,
        namespace=namespace,
    )

    return len(chunks)
