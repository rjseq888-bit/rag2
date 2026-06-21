from typing import List
from openai import AzureOpenAI
from rag.core.interfaces import IEmbeddingProvider

class AzureOpenAIEmbeddings(IEmbeddingProvider):
    def __init__(self, api_key: str, azure_endpoint: str, api_version: str = "2024-02-01", azure_deployment: str = "text-embedding-ada-002"):
        self.client = AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=azure_endpoint
        )
        self.azure_deployment = azure_deployment

    def embed_text(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=[text],
            model=self.azure_deployment
        )
        return response.data[0].embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        # Azure OpenAI also supports batching, typically up to 2048 inputs per request
        batch_size = 500
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.azure_deployment
            )
            all_embeddings.extend([data.embedding for data in response.data])
        return all_embeddings
