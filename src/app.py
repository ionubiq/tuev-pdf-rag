import chainlit as cl

# extract_text_chunks and extract_table_chunks are now called inside get_or_build_stores
from vector_store import get_or_build_stores
from rag_chain import build_rag_chain

PDF_PATH     = "./documents/tuev_report.pdf"
TEXT_DIR     = "./chroma_text_db"
TABLE_DIR    = "./chroma_table_db"
FORCE_REBUILD = False   # Set True to re-embed after replacing the PDF

@cl.on_chat_start
async def start():
    await cl.Message(content="Initialising TüV RAG — one moment...").send()

    text_store, table_store = get_or_build_stores(
        pdf_path=PDF_PATH,
        text_dir=TEXT_DIR,
        table_dir=TABLE_DIR,
        force_rebuild=FORCE_REBUILD,
    )

    chain = build_rag_chain(text_store, table_store)
    cl.user_session.set("chain", chain)

    await cl.Message(content="Ready! Ask me anything about the TüV report.").send()

@cl.on_message
async def main(message: cl.Message):
    chain = cl.user_session.get("chain")
    print(message.content)
    response = await chain.ainvoke(message.content)
    print(response)
    await cl.Message(content=response).send()