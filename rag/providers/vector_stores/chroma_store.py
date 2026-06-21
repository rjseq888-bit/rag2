from typing import List
import logging
import chromadb
from chromadb.config import Settings
from rag.core.interfaces import IVectorStore
from rag.core.models import Chunk, QueryResult

logger = logging.getLogger(__name__)

class ChromaVectorStore(IVectorStore):
    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "rag_collection"):
        self.client = chromadb.PersistentClient(path=persist_directory, settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(name=collection_name)
        logger.info(f"ChromaDB initialized: persist_dir='{persist_directory}', collection='{collection_name}'")

    @staticmethod
    def _flatten_metadata(metadata: dict) -> dict:
        """ChromaDB only accepts str, int, float, bool metadata values.
        Flatten any non-primitive values to strings."""
        flat = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                flat[k] = v
            elif v is None:
                flat[k] = ""
            else:
                flat[k] = str(v)
        return flat

    def add(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
            
        ids = [chunk.id for chunk in chunks]
        embeddings = [chunk.embedding for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [self._flatten_metadata(chunk.metadata) for chunk in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        logger.info(f"Added {len(chunks)} chunks to vector store.")

    def search(self, query_embedding: List[float], top_k: int = 4) -> List[QueryResult]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        query_results = []
        if not results['ids'] or not results['ids'][0]:
            return query_results

        for i in range(len(results['ids'][0])):
            chunk_id = results['ids'][0][i]
            content = results['documents'][0][i]
            metadata = results['metadatas'][0][i]
            score = results['distances'][0][i] if 'distances' in results and results['distances'] else 0.0
            
            chunk = Chunk(
                id=chunk_id,
                document_id=metadata.get('document_id', 'unknown'),
                content=content,
                metadata=metadata,
                embedding=None  # Don't return embedding to save memory
            )
            query_results.append(QueryResult(chunk=chunk, score=score))

        return query_results
