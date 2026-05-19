import re
import camelot
import pandas as pd
from typing import List

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from logger import get_logger, log_chunks

# Initialise module-level logger
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text_chunks(pdf_path: str) -> List[Document]:
    """
    Load text content with PyMuPDF and split into overlapping chunks.

    PyMuPDF (fitz) is fast and preserves reading order well.
    chunk_size=1000 / overlap=100 is a reasonable default for
    paragraph-length prose mixed with short caption lines.
    """
    logger.info(f"Extracting text chunks from {pdf_path}")
    loader = PyMuPDFLoader(pdf_path)
    pages = loader.load()
    logger.debug(f"Loaded {len(pages)} pages from PDF")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    logger.info(f"Split into {len(chunks)} text chunks")

    for chunk in chunks:
        # Mark chunks that look like they still contain table remnants
        # (pipe-separated runs, box-drawing chars, dense digit sequences)
        if re.search(
            r"\|\s+\||\+[-+]+\+|[┌└─┐┘]|\d+\s+\d+\s+\d+\s+\d+",
            chunk.page_content,
        ):
            chunk.metadata["doc_type"] = "mixed"
        else:
            chunk.metadata["doc_type"] = "text"

    logger.debug("Text chunk details:")
    log_chunks(logger, chunks, "text")
    return chunks


# ---------------------------------------------------------------------------
# Table extraction
# ---------------------------------------------------------------------------

def _table_to_prose(df: pd.DataFrame) -> str:
    """
    Produce a short natural-language summary of a table for semantic search.

    Markdown alone embeds poorly for questions like "how does a 5-year-old
    Golf perform?" — adding a prose header with column names and a few
    sample rows gives the embedder something to latch onto.
    """
    headers = df.columns.tolist()
    lines = [f"Table with columns: {', '.join(headers)}"]
    for _, row in df.head(5).iterrows():
        lines.append(" | ".join(str(c) for c in row))
    return "\n".join(lines)


def extract_table_chunks(pdf_path: str) -> List[Document]:
    """
    Extract tables with Camelot (lattice flavour) and convert each to a
    Document combining a markdown representation and a short prose summary.

    Why Camelot over pdfplumber for this document?
    TÜV reports use ruled tables (visible grid lines). Camelot's lattice
    mode traces those lines explicitly, giving much cleaner cell boundaries
    than pdfplumber's whitespace heuristics.

    Large tables are split into 1000-char chunks so no single embedding
    input exceeds the model's token budget.
    """
    table_docs: List[Document] = []

    try:
        tables = camelot.read_pdf(pdf_path, pages="all", flavor="lattice")
        print(f"Camelot found {len(tables)} tables")
    except Exception as exc:
        print(f"Camelot table extraction failed: {exc}")
        return table_docs

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )

    for idx, table in enumerate(tables):
        if table.df.empty:
            continue

        # Normalise — ensure all headers and cells are plain strings
        df = table.df.copy()
        df.columns = df.columns.map(str)
        df = df.astype(str)

        markdown = df.to_markdown(index=False)
        prose = _table_to_prose(df)
        combined = f"{markdown}\n\n{prose}"

        doc = Document(
            page_content=combined,
            metadata={
                "doc_type": "table",
                "table_index": idx,
                "page": table.page,
                "source": pdf_path,
            },
        )

        # Split only if the combined representation is large
        chunks = splitter.split_documents([doc])
        table_docs.extend(chunks)

    return table_docs