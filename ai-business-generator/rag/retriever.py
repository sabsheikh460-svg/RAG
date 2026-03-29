from __future__ import annotations

import re
from pathlib import Path

from langchain_chroma import Chroma

from utils.embeddings import LocalHashEmbeddings


BASE_DIR = Path(__file__).resolve().parent.parent
PERSIST_DIR = BASE_DIR / "storage" / "chroma"


def _normalize_preview_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        tokens = line.split(" ")
        single_ratio = (sum(1 for t in tokens if len(t) == 1) / len(tokens)) if tokens else 0
        if len(tokens) >= 6 and single_ratio >= 0.7:
            line = "".join(tokens)
            line = re.sub(r"([a-z])([A-Z])", r"\1 \2", line)

        lines.append(line)

    return "\n".join(lines)


def _clip(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def get_rag_context(query: str, k: int = 2, max_chars_per_chunk: int = 350, max_total_chars: int = 1200) -> str:
    if not PERSIST_DIR.exists():
        return "No vector database found. Run ingestion after adding files in ./data."

    vectorstore = Chroma(
        persist_directory=str(PERSIST_DIR),
        collection_name="business_knowledge",
        embedding_function=LocalHashEmbeddings(),
    )
    docs = vectorstore.similarity_search(query, k=k)

    if not docs:
        return "No relevant RAG context found."

    context_blocks = []
    total_chars = 0
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "n/a")
        cleaned = _normalize_preview_text(doc.page_content)
        cleaned = _clip(cleaned, max_chars_per_chunk)

        block = f"[{idx}] source={source}, page={page}\n{cleaned}"
        if total_chars + len(block) > max_total_chars:
            break

        context_blocks.append(block)
        total_chars += len(block)

    return "\n\n".join(context_blocks) if context_blocks else "No relevant RAG context found."