"""
rag_pipeline.py
───────────────
RAG pipeline: PDF → chunks → FAISS (local disk) → OpenAI GPT-4o

IMPORTANT — filename rules:
  Save this file as exactly:  rag_pipeline.py   (all lowercase, underscore)
  Save embeddings as exactly:  embeddings.py     (all lowercase)
  Save the UI as exactly:      app.py            (all lowercase)

Local FAISS storage: ~/.ai_chatbot/faiss_db/   (created automatically)
API key source:      .env  in the same folder as app.py
"""

from __future__ import annotations

# ── sys.path fix: resolve our own directory so 'embeddings' is always found ──
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # folder containing this file
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ── Standard library ──────────────────────────────────────────────────────────
import os
import pickle
import hashlib
from io import BytesIO
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional, Callable

# ── Third-party ───────────────────────────────────────────────────────────────
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# ── Local module (always importable thanks to sys.path fix above) ─────────────
from embeddings import TFIDFEmbeddings

# ── Load .env from the same folder as this file ───────────────────────────────
load_dotenv(dotenv_path=_HERE / ".env")

# ── Storage paths (fixed, user home dir) ─────────────────────────────────────
LOCAL_STORE_DIR  = Path.home() / ".ai_chatbot" / "faiss_db"
FAISS_INDEX_PATH = LOCAL_STORE_DIR / "faiss_index"
META_FILE        = LOCAL_STORE_DIR / "doc_meta.pkl"

# ── RAG constants ─────────────────────────────────────────────────────────────
CHUNK_SIZE    = 600
CHUNK_OVERLAP = 100
TOP_K         = 5
EMBED_DIM     = 512
OPENAI_MODEL  = "gpt-4o"


# ── Directory helpers ─────────────────────────────────────────────────────────

def ensure_store_dir() -> Path:
    LOCAL_STORE_DIR.mkdir(parents=True, exist_ok=True)
    return LOCAL_STORE_DIR


def store_info() -> Dict[str, Any]:
    """Return storage location and size info (shown in the UI)."""
    ensure_store_dir()
    size_mb = 0.0
    if FAISS_INDEX_PATH.exists():
        size_mb = sum(
            f.stat().st_size for f in FAISS_INDEX_PATH.rglob("*") if f.is_file()
        ) / 1_048_576
    return {
        "path"    : str(LOCAL_STORE_DIR),
        "index"   : str(FAISS_INDEX_PATH),
        "exists"  : FAISS_INDEX_PATH.exists(),
        "size_mb" : round(size_mb, 3),
    }


# ── API key ───────────────────────────────────────────────────────────────────

def get_openai_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or "placeholder" in key:
        raise ValueError(
            "OPENAI_API_KEY is not set.\n"
            "Edit the .env file in your project folder and add:\n"
            "  OPENAI_API_KEY=sk-proj-..."
        )
    return key


# ── Metadata persistence ──────────────────────────────────────────────────────

def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _load_meta() -> Dict[str, Any]:
    if META_FILE.exists():
        with open(META_FILE, "rb") as f:
            return pickle.load(f)
    return {}


def _save_meta(meta: Dict[str, Any]) -> None:
    ensure_store_dir()
    with open(META_FILE, "wb") as f:
        pickle.dump(meta, f)


# ── PDF extraction ────────────────────────────────────────────────────────────

def pdf_to_documents(file_bytes: bytes, filename: str) -> Tuple[List[Document], int]:
    """Extract text from each PDF page → list of LangChain Documents."""
    reader  = PdfReader(BytesIO(file_bytes))
    n_pages = len(reader.pages)
    docs: List[Document] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(
                page_content=text,
                metadata={"source": filename, "page": i + 1, "total_pages": n_pages},
            ))
    return docs, n_pages


# ── Text splitting ────────────────────────────────────────────────────────────

def split_documents(docs: List[Document]) -> List[Document]:
    return RecursiveCharacterTextSplitter(
        chunk_size      = CHUNK_SIZE,
        chunk_overlap   = CHUNK_OVERLAP,
        separators      = ["\n\n", "\n", ". ", " ", ""],
        length_function = len,
        add_start_index = True,
    ).split_documents(docs)


# ── FAISS local store ─────────────────────────────────────────────────────────

def _make_embeddings() -> TFIDFEmbeddings:
    return TFIDFEmbeddings(dim=EMBED_DIM)


def load_vector_store() -> Optional[FAISS]:
    """Load FAISS index from local disk. Returns None if not yet created."""
    if FAISS_INDEX_PATH.exists():
        try:
            return FAISS.load_local(
                str(FAISS_INDEX_PATH),
                _make_embeddings(),
                allow_dangerous_deserialization=True,
            )
        except Exception:
            return None
    return None


def _save_vector_store(store: FAISS) -> None:
    """Persist FAISS index to local disk."""
    ensure_store_dir()
    store.save_local(str(FAISS_INDEX_PATH))


# ── Ingestion pipeline ────────────────────────────────────────────────────────

def ingest_pdf(
    file_bytes  : bytes,
    filename    : str,
    progress_cb : Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Full pipeline: PDF → chunks → embeddings → FAISS → saved to local disk.
    Idempotent: same file (matched by MD5 hash) is skipped automatically.
    """
    ensure_store_dir()
    meta  = _load_meta()
    fhash = _md5(file_bytes)

    # Already indexed?
    if fhash in {v.get("hash") for v in meta.values()}:
        cached = meta.get(filename, {"pages": 0, "chunks": 0, "hash": fhash})
        cached["cached"] = True
        return cached

    def _cb(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    _cb(0.05, "📄 Extracting PDF pages…")
    raw_docs, n_pages = pdf_to_documents(file_bytes, filename)

    _cb(0.25, "✂️  Splitting into chunks…")
    chunks   = split_documents(raw_docs)
    n_chunks = len(chunks)

    _cb(0.50, f"🔢 Embedding {n_chunks} chunks…")
    emb      = _make_embeddings()
    existing = load_vector_store()
    if existing is not None:
        existing.add_documents(chunks)
        store = existing
    else:
        store = FAISS.from_documents(chunks, emb)

    _cb(0.85, f"💾 Saving FAISS index → {LOCAL_STORE_DIR} …")
    _save_vector_store(store)

    doc_meta: Dict[str, Any] = {
        "pages"       : n_pages,
        "chunks"      : n_chunks,
        "hash"        : fhash,
        "uploaded_at" : datetime.now(),
        "stored_at"   : str(LOCAL_STORE_DIR),
        "cached"      : False,
    }
    meta[filename] = doc_meta
    _save_meta(meta)

    _cb(1.0, "✅ Done!")
    return doc_meta


def reset_store() -> None:
    """Delete local FAISS index and metadata."""
    import shutil
    if FAISS_INDEX_PATH.exists():
        shutil.rmtree(FAISS_INDEX_PATH)
    if META_FILE.exists():
        META_FILE.unlink()


# ── LangChain RAG chain (LCEL) ────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a helpful and precise AI document assistant.

Answer questions STRICTLY based on the retrieved document context below.
Be clear and structured. Cite the page number when possible.

RULES:
- If the answer is in the context → reply thoroughly using markdown formatting.
- If the answer is NOT in the context → say exactly:
  "I couldn't find that information in the uploaded documents."
- Never fabricate information. Stay within the provided context only.

RETRIEVED CONTEXT:
{context}
"""


def _format_docs(docs: List[Document]) -> str:
    sep   = "\n\n" + ("─" * 60) + "\n\n"
    parts = []
    for i, d in enumerate(docs, 1):
        src  = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        parts.append(f"[Chunk {i} | {src} | Page {page}]\n{d.page_content}")
    return sep.join(parts)


def build_rag_chain():
    """
    Build and return (chain, retriever).
    Loads FAISS from local disk; reads OpenAI key from .env.
    """
    store = load_vector_store()
    if store is None:
        raise ValueError(
            "No FAISS index found on disk.\n"
            "Please upload and index a PDF first."
        )

    retriever = store.as_retriever(
        search_type   = "similarity",
        search_kwargs = {"k": TOP_K},
    )

    llm = ChatOpenAI(
        model       = OPENAI_MODEL,
        api_key     = get_openai_key(),
        temperature = 0.1,
        max_tokens  = 1500,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        ("human",  "{question}"),
    ])

    chain = (
        {
            "context" : retriever | RunnableLambda(_format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def get_sources(retriever, question: str) -> List[Document]:
    """Fetch source documents for citation display."""
    return retriever.invoke(question)