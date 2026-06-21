import os
import uuid
import shutil
import logging
from fastapi import FastAPI, Depends, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from pydantic import BaseModel

from rag.pipeline.engine import RAGEngine
from rag.core.models import GenerateRequest, GenerateResponse
from rag.providers.loaders.factory import LoaderFactory
from api.dependencies import get_rag_engine

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Modular RAG API",
    description="A production-grade, highly modular RAG API.",
    version="1.0.0"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure temp directory exists for uploads
os.makedirs("./temp_uploads", exist_ok=True)

class IngestResponse(BaseModel):
    message: str
    chunks_added: int

class HealthResponse(BaseModel):
    status: str
    version: str

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for load balancers and orchestrators."""
    return HealthResponse(status="healthy", version="1.0.0")

@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Upload a file (PDF, TXT, CSV) to be embedded and added to the vector store."""
    # Sanitize filename to prevent path traversal
    safe_filename = f"{uuid.uuid4()}_{os.path.basename(file.filename)}"
    temp_path = os.path.join("./temp_uploads", safe_filename)
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        loader = LoaderFactory.get_loader(temp_path)
        chunks_added = engine.ingest(loader, temp_path)
        
        logger.info(f"Ingested file '{file.filename}': {chunks_added} chunks added.")
        return IngestResponse(
            message=f"Successfully ingested {file.filename}",
            chunks_added=chunks_added
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to ingest file '{file.filename}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/ingest/web", response_model=IngestResponse)
async def ingest_web(
    url: str = Form(...),
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Ingest a web page."""
    try:
        loader = LoaderFactory.get_loader(url)
        chunks_added = engine.ingest(loader, url)
        
        logger.info(f"Ingested web page '{url}': {chunks_added} chunks added.")
        return IngestResponse(
            message=f"Successfully ingested {url}",
            chunks_added=chunks_added
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to ingest web page '{url}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=GenerateResponse)
async def query(
    request: GenerateRequest,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Query the RAG system and generate an answer."""
    try:
        logger.info(f"Query received: '{request.query[:100]}...' (top_k={request.top_k})")
        response = await engine.query(request.query, top_k=request.top_k)
        return response
    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "Welcome to Modular RAG API. Check out /docs for interactive endpoints."}
