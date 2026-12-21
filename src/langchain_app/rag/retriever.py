from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.documents import Document
from ..core.config import TenantConfig
from ..core.llm_factory import build_llm

CHROMA_PERSIST_PATH = "./data/chroma_db"

RAG_PROMPT = ChatPromptTemplate.from_template("""
You are an assistant answering questions from provided documents.
Use ONLY the context below. If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer:
""")


def _format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


async def aquery_rag(
    question: str,
    collection_name: str,
    config: TenantConfig,
    k: int = 4,
) -> dict:
    """
    RAG query pipeline:
    question → Chroma similarity search → LLM → answer

    Uses RunnableParallel to simultaneously:
    - retrieve + format context
    - pass the question through unchanged
    Both results feed into the RAG prompt.
    """
    embeddings = OllamaEmbeddings(model=config.embedding_model, base_url=config.base_url)
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_PATH,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    llm = build_llm(config)

    chain = (
        RunnableParallel(
            context=retriever | _format_docs,
            question=RunnablePassthrough(),
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    # Retrieve separately to return source snippets alongside the answer
    retrieved_docs = await retriever.ainvoke(question)
    answer = await chain.ainvoke(question)

    return {
        "answer": answer,
        "sources": [doc.page_content[:200] + "..." for doc in retrieved_docs],
    }


async def get_rag_context(
    question: str,
    collection_name: str,
    config: TenantConfig,
    k: int = 4,
) -> tuple[str, list[str]]:
    """
    Retrieves relevant chunks from Chroma for a question.
    Returns (formatted_context_string, source_snippets).
    Used by /chat/contextual to fetch context before calling the LLM.
    """
    embeddings = OllamaEmbeddings(model=config.embedding_model, base_url=config.base_url)
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_PATH,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = await retriever.ainvoke(question)
    context = _format_docs(docs)
    sources = [doc.page_content[:200] + "..." for doc in docs]
    return context, sources
