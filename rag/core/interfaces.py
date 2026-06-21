from abc import ABC, abstractmethod
from typing import List, AsyncGenerator
from rag.core.models import Document, Chunk, QueryResult

class IDocumentLoader(ABC):
    @abstractmethod
    def load(self, source: str) -> List[Document]:
        """Load documents from a source (e.g., file path, URL)."""
        pass

class ITextSplitter(ABC):
    @abstractmethod
    def split(self, documents: List[Document]) -> List[Chunk]:
        """Split documents into smaller chunks."""
        pass

class IEmbeddingProvider(ABC):
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """Embed a single string."""
        pass
        
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of strings."""
        pass

class IVectorStore(ABC):
    @abstractmethod
    def add(self, chunks: List[Chunk]) -> None:
        """Add chunks (with embeddings) to the vector store."""
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 4) -> List[QueryResult]:
        """Search for the most similar chunks."""
        pass

class ILLMProvider(ABC):
    @abstractmethod
    async def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Generate a response using the LLM asynchronously."""
        pass

    @abstractmethod
    async def generate_stream(self, prompt: str, system_prompt: str = "") -> AsyncGenerator[str, None]:
        """Generate a streaming response using the LLM asynchronously."""
        pass

class IReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, results: List[QueryResult], top_k: int = 4) -> List[QueryResult]:
        """Re-rank a list of results based on the query."""
        pass
