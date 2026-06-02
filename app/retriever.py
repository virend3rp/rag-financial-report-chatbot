import os
import yaml
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone as PineconeVectorStore
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import RateLimitError, APIConnectionError, APITimeoutError

# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

TOP_K = config["retrieval"]["top_k"]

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
# Retrieval
# --------------------------------------------------

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    reraise=True,
)
def retrieve_documents(query: str, namespace: str, k: int = TOP_K):
    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        namespace=namespace,
    )

    return vector_store.similarity_search(query, k=k)
