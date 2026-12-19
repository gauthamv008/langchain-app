from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from ..core.config import TenantConfig

CHROMA_PERSIST_PATH = "./data/chroma_db"


def get_embeddings(config: TenantConfig) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.embedding_model, base_url=config.base_url)


async def ingest_text(
    text: str,
    collection_name: str,
    config: TenantConfig,
) -> dict:
    """
    RAG ingest pipeline:
    raw text → RecursiveCharacterTextSplitter → OllamaEmbeddings → Chroma

    chunk_overlap prevents context loss at chunk boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = splitter.split_documents([Document(page_content=text)])

    embeddings = get_embeddings(config)
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_PERSIST_PATH,
    )
    return {"chunks_stored": len(docs), "collection": collection_name}
