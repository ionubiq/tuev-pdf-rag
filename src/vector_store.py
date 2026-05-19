import os
from typing import List

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

from document_loader import extract_text_chunks, extract_table_chunks


def _get_embeddings() -> OpenAIEmbeddings:
    """
    Centralised embeddings factory.

    Swap this return value to use HuggingFace locally:
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    """
    return OpenAIEmbeddings(model="text-embedding-3-small")


def _build_store(
    docs: List[Document],
    collection_name: str,
    persist_dir: str,
    batch_size: int = 50,
) -> Chroma:
    """
    Create a new Chroma collection and add documents in safe batches.

    Batching avoids hitting the OpenAI embedding API's per-request token
    limit (which the old code hit with large table chunks).
    """
    embeddings = _get_embeddings()
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        print(f"  [{collection_name}] embedding batch {i // batch_size + 1} "
              f"({len(batch)} docs)")
        store.add_documents(batch)

    # Note: explicit .persist() is no longer needed in langchain-chroma ≥ 0.1
    return store


def _load_store(collection_name: str, persist_dir: str) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=_get_embeddings(),
        persist_directory=persist_dir,
    )


def _store_exists(persist_dir: str) -> bool:
    return os.path.isdir(persist_dir) and any(os.scandir(persist_dir))


def get_or_build_stores(
    pdf_path: str,
    text_dir: str = "./chroma_text_db",
    table_dir: str = "./chroma_table_db",
    force_rebuild: bool = False,
) -> tuple[Chroma, Chroma]:
    """
    Return (text_store, table_store), building from scratch only when needed.

    Splitting text and tables into separate collections lets us tune
    retrieval independently — e.g. fetch more table chunks for statistical
    questions and more text chunks for explanatory ones.

    Args:
        pdf_path:   Path to the PDF document to process
        text_dir:   Persistence directory for the text collection.
        table_dir:  Persistence directory for the table collection.
        force_rebuild: Wipe and re-embed even if collections exist on disk.

    Returns:
        A (text_store, table_store) tuple, both ready to query.
    """
    #from src.document_loader import extract_text_chunks, extract_table_chunks

    if not force_rebuild and _store_exists(text_dir) and _store_exists(table_dir):
        print("Loading persisted vector stores from disk...")
        return _load_store("car_inspection_text", text_dir), \
               _load_store("car_inspection_tables", table_dir)

    print("Extracting documents from PDF and building vector stores...")
    text_docs = extract_text_chunks(pdf_path)
    table_docs = extract_table_chunks(pdf_path)

    text_store = _build_store(text_docs, "car_inspection_text", text_dir)
    table_store = _build_store(table_docs, "car_inspection_tables", table_dir,
                                batch_size=5)   # smaller batches for large table chunks
    return text_store, table_store