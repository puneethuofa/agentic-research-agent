from __future__ import annotations

import functools
import pathlib

INDEX_DIR = pathlib.Path(__file__).parent / "index"


@functools.lru_cache(maxsize=1)
def _load_vectorstore():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    if not INDEX_DIR.exists():
        return None

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


def retrieve(query: str, k: int = 3) -> list[dict]:
    vectorstore = _load_vectorstore()
    if vectorstore is None:
        return []

    docs = vectorstore.similarity_search(query, k=k)
    return [
        {"content": d.page_content, "source": d.metadata.get("source", "unknown")}
        for d in docs
    ]
