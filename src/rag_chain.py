import re
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from logger import get_logger
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Query translation (English → German term augmentation)
# ---------------------------------------------------------------------------

_EN_TO_DE = {
    "car": "Auto", "vehicle": "Fahrzeug", "inspection": "Hauptuntersuchung",
    "technical": "technisch", "test": "Prüfung", "brake": "Bremse",
    "emission": "Emission", "light": "Licht", "steering": "Lenkung",
    "age": "Alter", "year": "Jahr", "old": "alt",
    "pass": "bestanden", "fail": "durchgefallen",
}


def _augment_with_german(query: str) -> str:
    """
    Append German equivalents of recognised English terms to the query.

    The TüV report is in German, so raw English queries miss relevant
    chunks. This lightweight approach avoids an extra LLM call while
    still improving recall for the most common automotive terms.
    """
    extra = [de for en, de in _EN_TO_DE.items()
                 if en in query.lower() and de.lower() not in query.lower()]
    return (query + " " + " ".join(extra)).strip() if extra else query


# ---------------------------------------------------------------------------
# Simple intent signals (no LLM, no Pydantic — just regex)
# ---------------------------------------------------------------------------

def _wants_table_data(query: str) -> bool:
    return bool(re.search(
        r"\b(statistic|number|percentage|rate|fail|pass|how many|how much)\b",
        query, re.IGNORECASE,
    ))


def _wants_explanation(query: str) -> bool:
    return bool(re.search(
        r"\b(why|how|explain|reason|describe|what causes)\b",
        query, re.IGNORECASE,
    ))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    text_store: Chroma,
    table_store: Chroma,
    k_text: int = 4,
    k_table: int = 4,
) -> str:
    """
    Retrieve relevant chunks from both stores and format them as context.

    Retrieval counts are tuned based on lightweight intent signals:
    - Statistical questions get more table chunks, fewer text chunks.
    - Explanatory questions get more text chunks, fewer table chunks.
    - Everything else gets a balanced mix.

    This replaces the old ThreadPoolExecutor + QueryPlan machinery with
    a straightforward, readable approach that's easy to tune.
    """
    translated = _augment_with_german(query)

    if _wants_table_data(query) and not _wants_explanation(query):
        k_table, k_text = 6, 2
    elif _wants_explanation(query) and not _wants_table_data(query):
        k_table, k_text = 2, 6

    table_docs = table_store.similarity_search(translated, k=k_table)
    text_docs  = text_store.similarity_search(translated,  k=k_text)

    # Deduplicate by content hash across both result sets
    seen: set = set()
    unique_docs: list[Document] = []
    for doc in table_docs + text_docs:
        h = hash(doc.page_content)
        if h not in seen:
            seen.add(h)
            unique_docs.append(doc)

    # Format: tables first (LLMs tend to read top-down and tables are denser)
    sections = []
    table_chunks = [d for d in unique_docs if d.metadata.get("doc_type") == "table"]
    text_chunks  = [d for d in unique_docs if d.metadata.get("doc_type") != "table"]

    if table_chunks:
        sections.append("### TABLE DATA ###")
        for i, d in enumerate(table_chunks, 1):
            sections.append(f"TABLE {i}:{d.page_content}")

    if text_chunks:
        sections.append("### TEXT CONTENT ###")
        for i, d in enumerate(text_chunks, 1):
            sections.append(f"TEXT {i}:{d.page_content}")

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Prompt + chain
# ---------------------------------------------------------------------------

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
    You are an expert assistant analysing German TüV car inspection data.
    Answer using ONLY the provided context. When referencing statistics, always cite the
    car make, model, and age group. Cite the source section (TABLE 1, TEXT 2, etc.).
    If the answer is not in the context, say: "The document does not contain this information." """),
    ("human", "Context:\n{context}\nQuestion: {question}"),
])



def build_rag_chain(
    text_store: Chroma,
    table_store: Chroma,
    model_name: str = "gpt-5-nano",
):
    """
    Build a simple RAG chain that retrieves from both stores then calls the LLM.

    The retrieval step is a plain function call rather than a LangChain
    retriever object — this makes it trivial to pass two stores and apply
    custom deduplication logic without fighting the retriever abstraction.
    """
    llm = ChatOpenAI(model=model_name)

    chain = (
        {
            "context": lambda q: (logger.debug(f"Retrieving context for query: {q!r}") or retrieve(q, text_store, table_store)),
            "question": lambda q: q,
        }
        | _PROMPT
        | RunnableLambda(lambda d: (logger.info(f"LLM Prompt:\n{d}"), d)[1])
        | llm
        | RunnableLambda(lambda resp: (logger.debug(f"LLM raw response: {resp!r}"), resp)[1])
        | StrOutputParser()
    )
    return chain