import yaml
from typing import Dict, Generator, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.callbacks import BaseCallbackHandler
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import RateLimitError, APIConnectionError, APITimeoutError
from app.retriever import retrieve_documents
from app.prompts import rag_prompt, format_docs

# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

LLM_MODEL = config["models"]["llm_model"]

# --------------------------------------------------
# Non-streaming chain
# --------------------------------------------------

llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=0,
)

generation_chain = rag_prompt | llm | StrOutputParser()

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    reraise=True,
)
def run_rag(query: str, namespace: str = "ril-demo") -> Dict:
    docs = retrieve_documents(query, namespace=namespace)

    if not docs:
        return {
            "answer": "The information is not available in the provided document.",
            "sources": [],
        }

    context = format_docs(docs)

    answer = generation_chain.invoke(
        {"context": context, "question": query}
    )

    seen = set()
    sources: List[Dict] = []

    for d in docs:
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            sources.append({
                "page": d.metadata.get("page"),
                "source": d.metadata.get("source"),
            })

    return {
        "answer": answer,
        "sources": sources,
    }

# --------------------------------------------------
# Streaming chain
# --------------------------------------------------

class StreamingHandler(BaseCallbackHandler):
    def __init__(self):
        self.tokens: List[str] = []

    def on_llm_new_token(self, token: str, **kwargs):
        self.tokens.append(token)

def run_rag_stream(
    query: str,
    namespace: str = "ril-demo",
) -> Generator[str, None, None]:

    docs = retrieve_documents(query, namespace=namespace)

    if not docs:
        yield "The information is not available in the provided document."
        return

    context = format_docs(docs)

    handler = StreamingHandler()

    llm_stream = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        streaming=True,
        callbacks=[handler],
    )

    chain = rag_prompt | llm_stream

    chain.invoke(
        {"context": context, "question": query}
    )

    for token in handler.tokens:
        yield token
