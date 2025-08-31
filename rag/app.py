"""
FastAPI RAG microservice tailored for Microsoft Copilot Studio integration.
- Local-first: persists vectors with Chroma in ./chroma_db
- REST actions that Copilot Studio can call (query, ingest, stats, clear)
- Auth via x-api-key header (set SERVICE_API_KEY in .env or environment)
- Works with OpenAI or Azure OpenAI (auto-detects from env)
"""

import os
import io
import base64
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load .env for local dev (optional)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# LangChain / Chroma
import chromadb
from chromadb.config import Settings as ChromaSettings

try:
    from langchain_core.documents import Document
except Exception:
    from langchain.schema import Document  # fallback for older LC

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# LLMs (OpenAI or Azure OpenAI)
from langchain_openai import ChatOpenAI, AzureChatOpenAI

# -----------------------------------------------------------------------------
# Config & Logger
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("copilot-rag")

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "text_rag_collection")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

SERVICE_API_KEY = os.getenv("SERVICE_API_KEY")  # optional; if set, required on all calls

# -----------------------------------------------------------------------------
# Auth dependency for FastAPI
# -----------------------------------------------------------------------------

def api_key_auth(x_api_key: Optional[str] = Header(default=None)):
    if SERVICE_API_KEY:  # enforce only if configured
        if not x_api_key or x_api_key != SERVICE_API_KEY:
            raise HTTPException(status_code=401, detail="Invalid or missing x-api-key")

# -----------------------------------------------------------------------------
# Core RAG components
# -----------------------------------------------------------------------------

class TextFileProcessor:
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        lines = text.split("\n")
        cleaned = [ln.strip() for ln in lines if ln.strip()]
        return "\n".join(cleaned)

    def to_documents(self, text: str, source: str = "local") -> List[Document]:
        text = self._clean_text(text)
        if not text.strip():
            return []
        chunks = self.text_splitter.split_text(text)
        docs: List[Document] = []
        for i, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": source,
                        "chunk_id": i,
                        "total_chunks": len(chunks),
                        "type": "text",
                    },
                )
            )
        return docs

class ChromaDBVectorStore:
    def __init__(self, collection_name: str = COLLECTION_NAME, persist_directory: str = PERSIST_DIR):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # Chroma persistent client
        self.client = chromadb.PersistentClient(path=self.persist_directory)

        # Embeddings (CPU-friendly)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
        )

        # LangChain VectorStore wrapper for Chroma
        self.vs = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )

    def add_documents(self, docs: List[Document]):
        if not docs:
            return 0
        self.vs.add_documents(docs)
        return len(docs)

    def retriever(self, k: int = 5):
        return self.vs.as_retriever(search_kwargs={"k": k})

    def clear(self):
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        # re-init collection
        self.vs = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )

# -----------------------------------------------------------------------------
# LLM Factory (OpenAI or Azure OpenAI)
# -----------------------------------------------------------------------------

def build_llm() -> Any:
    """Chooses OpenAI or Azure OpenAI based on environment variables.

    OpenAI:
      - Requires OPENAI_API_KEY
    Azure OpenAI:
      - Requires AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT
    """
    azure_endpoint = os.getenv("OPENAI_ENDPOINT")
    azure_deployment = os.getenv("OPENAI_DEPLOYMENT")
    azure_key = os.getenv("OPENAI_API_KEY")

    if azure_endpoint and azure_deployment and azure_key:
        log.info("Using Azure OpenAI: %s / %s", azure_endpoint, azure_deployment)
        return AzureChatOpenAI(
            azure_deployment=azure_deployment,
            api_version=os.getenv("OPENAI_API_VERSION", "2024-05-01-preview"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        )

    # Fallback to OpenAI
    log.info("Using OpenAI Chat Completions API")
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
    )

# -----------------------------------------------------------------------------
# RAG Pipeline
# -----------------------------------------------------------------------------

class RAGPipeline:
    def __init__(self):
        self.processor = TextFileProcessor()
        self.store = ChromaDBVectorStore()
        self.llm = build_llm()
        self.qa = self._build_qa(self.store.retriever())

    def _build_qa(self, retriever):
        prompt = PromptTemplate(
            template=(
                "You are a helpful RAG assistant. Answer strictly using the provided context.\n"
                "If the answer is not in the context, say you don't know.\n\n"
                "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
            ),
            input_variables=["context", "question"],
        )
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            chain_type="stuff",
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )

    def ingest_text(self, text: str, source: str = "local") -> int:
        docs = self.processor.to_documents(text, source=source)
        added = self.store.add_documents(docs)
        # refresh retriever after adding new docs
        self.qa = self._build_qa(self.store.retriever())
        return added

    def query(self, question: str, k: int = 5) -> Dict[str, Any]:
        # Ensure retriever uses latest k
        self.qa = self._build_qa(self.store.retriever(k))
        result = self.qa({"query": question})
        answer: str = result["result"]
        sources = []
        for doc in result.get("source_documents", [])[:3]:
            meta = doc.metadata or {}
            sources.append({
                "source": meta.get("source", "unknown"),
                "chunk_id": meta.get("chunk_id", None),
                "preview": doc.page_content[:200],
            })
        return {"answer": answer, "sources": sources}

    def stats(self) -> Dict[str, Any]:
        # Use Chroma peek for collection stats
        try:
            info = self.store.vs._collection.peek()  # type: ignore[attr-defined]
        except Exception:
            info = {"metadatas": [], "documents": []}
        total = len(info.get("metadatas", []))
        per_file: Dict[str, Dict[str, int]] = {}
        for md in info.get("metadatas", []):
            src = (md or {}).get("source", "unknown")
            per_file.setdefault(src, {"chunks": 0})
            per_file[src]["chunks"] += 1
        return {"total_chunks": total, "files": per_file, "collection": self.store.collection_name}

    def clear(self):
        self.store.clear()
        self.qa = self._build_qa(self.store.retriever())

# -----------------------------------------------------------------------------
# FastAPI app & Schemas
# -----------------------------------------------------------------------------

app = FastAPI(title="Local RAG Service for Microsoft Copilot")

# CORS: keep permissive for local/dev; tighten for prod
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()

class IngestTextRequest(BaseModel):
    text: str = Field(..., description="Raw text to ingest")
    source: str = Field("local", description="A label for the source of the text")

class QueryRequest(BaseModel):
    question: str = Field(..., description="The user's question")
    top_k: int = Field(5, description="How many chunks to retrieve (1-10)")

@app.get("/healthz", tags=["system"], summary="Liveness probe")
def healthz():
    return {"status": "ok"}

@app.get("/", tags=["system"], summary="Service info")
def root():
    return {
        "service": "Local RAG for Microsoft Copilot",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }

@app.post("/v1/ingest/text", tags=["ingest"], summary="Ingest raw text" )
def ingest_text(req: IngestTextRequest, _auth: None = Depends(api_key_auth)):
    added = rag.ingest_text(req.text, source=req.source)
    return {"status": "success", "chunks_added": added}

@app.post("/v1/ingest/file", tags=["ingest"], summary="Ingest a text file (multipart)")
def ingest_file(file: UploadFile = File(...), source: str = Form("upload"), _auth: None = Depends(api_key_auth)):
    # Try to read as text with several encodings
    raw = file.file.read()
    encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]
    text = None
    for enc in encodings:
        try:
            text = raw.decode(enc)
            break
        except Exception:
            continue
    if text is None:
        raise HTTPException(status_code=400, detail="Unable to decode file as text")
    added = rag.ingest_text(text, source=f"{source}:{file.filename}")
    return {"status": "success", "file": file.filename, "chunks_added": added}

@app.post("/v1/ingest/base64", tags=["ingest"], summary="Ingest base64-encoded text")
def ingest_base64(content_b64: str = Form(...), source: str = Form("base64"), _auth: None = Depends(api_key_auth)):
    try:
        text = base64.b64decode(content_b64).decode("utf-8")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 or non-utf8 content")
    added = rag.ingest_text(text, source=source)
    return {"status": "success", "chunks_added": added}

@app.post("/v1/query", tags=["query"], summary="Ask a question against ingested content")
def query(req: QueryRequest, _auth: None = Depends(api_key_auth)):
    top_k = max(1, min(10, req.top_k))
    result = rag.query(req.question, k=top_k)
    return result

@app.get("/v1/stats", tags=["admin"], summary="Get collection stats")
def stats(_auth: None = Depends(api_key_auth)):
    return rag.stats()

@app.delete("/v1/clear", tags=["admin"], summary="Clear the collection")
def clear(_auth: None = Depends(api_key_auth)):
    rag.clear()
    return {"status": "cleared"}

# -----------------------------------------------------------------------------
# CLI convenience: uvicorn run instructions
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)
