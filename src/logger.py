"""
Centralised logging configuration for the PDF RAG pipeline.

Allows logging to both console and file. Key stages:
- document_loader: logs each extracted text/table chunk
- vector_store: logs embedding batch progress
- rag_chain: logs final retrieval context and full LLM prompt
"""

import logging
from pathlib import Path
from datetime import datetime


def _setup_logger(name: str, log_dir: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if function is called repeatedly
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.DEBUG)

    # Console handler (INFO and above)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # File handler (DEBUG and above) — includes module and line number
    if log_dir is None:
        log_dir = Path("./logs")
    else:
        log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(log_dir / f"rag_pipeline_{timestamp}.log")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)

    # Always attach the top-level "rag_pipeline” logger
    # so cross-module logs land in the same file
    pipeline_logger = logging.getLogger("rag_pipeline")
    pipeline_logger.setLevel(logging.DEBUG)
    if not pipeline_logger.hasHandlers():
        pipeline_logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Public factory — use `get_logger(__name__)` in modules."""
    return _setup_logger(name)


def log_chunks(logger: logging.Logger, chunks, chunk_type: str):
    """Helper to log each chunk with an index and metadata."""
    for i, chunk in enumerate(chunks, 1):
        meta = ", ".join(f"{k}={v}" for k, v in chunk.metadata.items())
        content_preview = chunk.page_content[:200].replace("\n", " ")
        logger.debug(
            f"[{chunk_type.upper()}_CHUNK {i}] "
            f"metadata={{{meta}}} | preview={content_preview}..."
        )
