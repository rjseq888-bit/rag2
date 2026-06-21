from typing import List
from rag.core.interfaces import IReranker
from rag.core.models import QueryResult

class SentenceTransformerReranker(IReranker):
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError(
                "Could not import sentence_transformers. "
                "Please install it with `pip install sentence-transformers`."
            )
            
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: List[QueryResult], top_k: int = 4) -> List[QueryResult]:
        if not results:
            return []

        # Create pairs of (query, document) for the cross-encoder
        pairs = [[query, res.chunk.content] for res in results]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Update scores in results (CrossEncoders output logits, higher is better)
        for i, res in enumerate(results):
            res.score = float(scores[i])
            
        # Sort by the new cross-encoder score in descending order
        reranked_results = sorted(results, key=lambda x: x.score, reverse=True)
        
        return reranked_results[:top_k]
