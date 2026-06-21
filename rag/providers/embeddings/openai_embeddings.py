from typing import List
from openai import OpenAI
from rag.core.interfaces import IEmbeddingProvider

class OpenAIEmbeddings(IEmbeddingProvider):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed_text(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=[text],
            model=self.model
        )
        return response.data[0].embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        # Handle batching safely, OpenAI accepts up to 2048 strings per request usually
        batch_size = 500
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model
            )
            all_embeddings.extend([data.embedding for data in response.data])
        return all_embeddings
