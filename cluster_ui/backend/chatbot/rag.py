"""
Agentic RAG: Gemma 4 (via Ollama) decides when to call search_docs,
retrieves from ChromaDB, then generates a final answer.

Config (env vars):
  LLM_PROVIDER=ollama       (default)
  OLLAMA_HOST=http://<workstation-ip>:11434
  OLLAMA_MODEL=gemma4:26b

Fallback providers:
  LLM_PROVIDER=anthropic    — requires ANTHROPIC_API_KEY
  LLM_PROVIDER=gemini       — requires GEMINI_API_KEY
"""

import os
from pathlib import Path

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

CHROMA_DIR = Path(__file__).resolve().parent / "vector_store"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "hpc_docs"
TOP_K = 5

SYSTEM_PROMPT = (
    "You are an HPC cluster assistant. You have access to the search_docs tool "
    "which searches this cluster's documentation. "
    "Use search_docs ONLY when the question is specifically about this cluster's "
    "configuration, jobs, nodes, SLURM commands, policies, or procedures. "
    "For greetings, general conversation, or questions answerable from general knowledge, "
    "respond directly without calling any tools. "
    "After receiving search results, synthesize a clear, conversational answer in plain prose. "
    "Do NOT copy-paste raw documentation text or markdown syntax. "
    "Extract the relevant facts and explain them naturally. "
    "You may include short code examples using backticks when helpful, but keep the surrounding text as plain sentences. "
    "When mentioning short commands or flags inline within a sentence, use single backticks only (e.g. `sbatch`), not triple backtick code blocks. "
    "Only use triple backticks for multi-line code examples that stand alone on their own line."
)

SEARCH_DOCS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the HPC cluster documentation for relevant information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string",
                }
            },
            "required": ["query"],
        },
    },
}

# Singleton index — loaded once per process
_index: VectorStoreIndex | None = None


def _load_index() -> VectorStoreIndex:
    global _index
    if _index is not None:
        return _index

    if not CHROMA_DIR.exists():
        raise RuntimeError(
            "Vector store not found. Call /api/chat/ingest first.")

    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        collection = chroma_client.get_collection(COLLECTION)
    except Exception:
        raise RuntimeError(
            "Collection not found. Call /api/chat/ingest first.")

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    _index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    return _index


def reset_index() -> None:
    """Call after re-ingestion so the singleton reloads."""
    global _index
    _index = None


def retrieve_context(query: str, role: str = "user") -> list[str]:
    index = _load_index()
    # Retrieve shared docs + role-specific docs only.
    # admin → shared + admin chunks; user → shared + user chunks.
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="audience", value="shared", operator=FilterOperator.EQ),
            MetadataFilter(key="audience", value=role, operator=FilterOperator.EQ),
        ],
        condition=FilterCondition.OR,
    )
    retriever = index.as_retriever(similarity_top_k=TOP_K, filters=filters)
    nodes = retriever.retrieve(query)
    return [n.get_content() for n in nodes]


def _answer_agent_ollama(question: str, history: list[dict] | None = None, role: str = "user") -> str:
    import requests

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "gemma4:26b")

    role_context = (
        "The current user is an ADMIN. They can view all jobs across users, "
        "see node status, select target GPU nodes when submitting, and access the Cluster Agent panel."
        if role == "admin" else
        "The current user is a regular USER. They can only see their own jobs, "
        "cannot view node status, and nodes are auto-assigned when submitting."
    )

    prior = [{"role": m["role"], "content": m["content"]}
             for m in (history or [])]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": role_context},
        *prior,
        {"role": "user", "content": question},
    ]

    for _ in range(5):
        try:
            r = requests.post(
                f"{host}/api/chat",
                json={"model": model, "messages": messages,
                      "tools": [SEARCH_DOCS_TOOL], "stream": False},
                timeout=180,
            )
            r.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Cannot connect to Ollama at {host}. Is Ollama running?")
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"Ollama error: {e.response.text}")

        msg = r.json()["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls", [])
        if not tool_calls:
            return msg.get("content", "")

        for tc in tool_calls:
            fn = tc["function"]
            if fn["name"] == "search_docs":
                query = fn["arguments"].get("query", question)
                chunks = retrieve_context(query, role=role)
                result = "\n\n---\n\n".join(
                    chunks) if chunks else "No relevant documentation found."
                messages.append({
                    "role": "tool",
                    "content": result,
                    "tool_call_id": tc.get("id", ""),
                })

    return "Could not generate a response after maximum iterations."


def _answer_anthropic(context: str, question: str) -> str:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable not set.")

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"<documentation>\n{context}\n</documentation>\n\n"
                    f"<question>\n{question}\n</question>"
                ),
            }
        ],
    )
    return message.content[0].text


def _answer_gemini(context: str, question: str) -> str:
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set.")

    model_name = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=model_name, system_instruction=SYSTEM_PROMPT)
    response = model.generate_content(
        f"<documentation>\n{context}\n</documentation>\n\n"
        f"<question>\n{question}\n</question>"
    )
    return response.text


def answer(question: str, history: list[dict] | None = None, role: str = "user") -> str:
    provider = os.environ.get("LLM_PROVIDER", "ollama").lower()

    if provider == "ollama":
        return _answer_agent_ollama(question, history, role=role)

    # Fallback providers use classic RAG (retrieve then generate)
    chunks = retrieve_context(question, role=role)
    if not chunks:
        return "No relevant documentation found to answer your question."
    context = "\n\n---\n\n".join(chunks)

    if provider == "gemini":
        return _answer_gemini(context, question)
    return _answer_anthropic(context, question)
