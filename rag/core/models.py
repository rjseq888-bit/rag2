from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class Document(BaseModel):
    """Represents a loaded document before splitting."""
    id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class Chunk(BaseModel):
    """Represents a chunk of a document after splitting."""
    id: str
    document_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None

class QueryResult(BaseModel):
    """Represents a chunk returned from a vector store search."""
    chunk: Chunk
    score: float  # Similarity score (e.g., cosine distance)

class GenerateRequest(BaseModel):
    """API request model for generation."""
    query: str
    top_k: int = 4
    
class GenerateResponse(BaseModel):
    """API response model for generation."""
    answer: str
    sources: List[Dict[str, Any]]
