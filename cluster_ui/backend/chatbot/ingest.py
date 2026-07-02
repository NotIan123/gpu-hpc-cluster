"""
Ingest markdown docs into ChromaDB vector store.

Usage:
    python -m chatbot.ingest          # from backend/ directory
    POST /api/chat/ingest             # via API
"""

from pathlib import Path

import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
CHROMA_DIR = Path(__file__).resolve().parent / "vector_store"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "hpc_docs"

# Maps doc filename stem → audience tag used for retrieval filtering.
# "shared" docs are returned for both admin and user queries.
_AUDIENCE_MAP = {
    "shared": "shared",
    "user": "user",
    "admin": "admin",
}


def _file_metadata(filepath: str) -> dict:
    stem = Path(filepath).stem.lower()
    return {"audience": _AUDIENCE_MAP.get(stem, "shared")}


def build_index() -> VectorStoreIndex:
    if not DOCS_DIR.exists() or not any(DOCS_DIR.glob("*.md")):
        raise FileNotFoundError(f"No .md files found in {DOCS_DIR}")

    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

    docs = SimpleDirectoryReader(
        str(DOCS_DIR),
        required_exts=[".md"],
        recursive=True,
        file_metadata=_file_metadata,
    ).load_data()

    parser = MarkdownNodeParser()
    nodes = parser.get_nodes_from_documents(docs)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection so re-ingestion doesn't duplicate
    try:
        chroma_client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = chroma_client.create_collection(COLLECTION)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    return index


if __name__ == "__main__":
    print("Ingesting docs...")
    build_index()
    print("Done.")
