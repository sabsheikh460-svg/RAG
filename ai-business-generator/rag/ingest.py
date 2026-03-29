from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.embeddings import LocalHashEmbeddings


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PERSIST_DIR = BASE_DIR / "storage" / "chroma"
COLLECTION_NAME = "business_knowledge"


def _load_documents(paths: Iterable[Path]):
    docs = []
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif suffix in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def _clear_collection() -> None:
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=LocalHashEmbeddings(),
    )
    try:
        vectorstore.delete_collection()
    except Exception:
        # If collection does not exist yet, continue.
        pass


def ingest_documents() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    candidate_files = [
        p
        for p in DATA_DIR.glob("**/*")
        if p.is_file()
        and p.name.lower() != "readme.md"
        and p.suffix.lower() in {".pdf", ".txt", ".md"}
    ]

    _clear_collection()

    if not candidate_files:
        return 0

    documents = _load_documents(candidate_files)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    if not chunks:
        return 0

    Chroma.from_documents(
        documents=chunks,
        embedding=LocalHashEmbeddings(),
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME,
    )
    return len(chunks)


if __name__ == "__main__":
    count = ingest_documents()
    print(f"Ingested chunks: {count}")