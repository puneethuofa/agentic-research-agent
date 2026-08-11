"""
Build a local FAISS index from src/knowledge_base/sample_docs.

Run this once before using the `rag_research` tool:
    python -m src.agent.rag.ingest

This is intentionally the same RAG pattern (LangChain + FAISS) already on
the candidate's resume — it isn't thrown away, it's repositioned as one
tool inside a larger agentic loop instead of being the whole system.
"""

from __future__ import annotations

import pathlib

INDEX_DIR = pathlib.Path(__file__).parent / "index"
DOCS_DIR = pathlib.Path(__file__).parent.parent.parent / "knowledge_base" / "sample_docs"


def build_index() -> None:
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    loader = DirectoryLoader(str(DOCS_DIR), glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents into {INDEX_DIR}")


if __name__ == "__main__":
    build_index()
