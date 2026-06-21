from typing import List, Dict, Any, AsyncGenerator, Optional
import logging
from rag.core.interfaces import ILLMProvider, IEmbeddingProvider, IVectorStore, ITextSplitter, IDocumentLoader, IReranker
from rag.core.models import GenerateResponse

logger = logging.getLogger(__name__)

class RAGEngine:
    def __init__(
        self,
        llm: ILLMProvider,
        embeddings: IEmbeddingProvider,
        vector_store: IVectorStore,
        text_splitter: ITextSplitter,
        reranker: Optional[IReranker] = None
    ):
        self.llm = llm
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.text_splitter = text_splitter
        self.reranker = reranker
        logger.info(
            f"RAGEngine initialized: reranker={'enabled' if reranker else 'disabled'}"
        )

    def ingest(self, loader: IDocumentLoader, source: str) -> int:
        """Loads, splits, embeds, and stores documents from a source."""
        # 1. Load
        documents = loader.load(source)
        if not documents:
            logger.warning(f"No documents loaded from source: {source}")
            return 0
        logger.info(f"Loaded {len(documents)} document(s) from '{source}'")
            
        # 2. Split
        chunks = self.text_splitter.split(documents)
        logger.info(f"Split into {len(chunks)} chunks")
        
        # 3. Embed
        texts_to_embed = [chunk.content for chunk in chunks]
        embeddings_list = self.embeddings.embed_batch(texts_to_embed)
        
        for chunk, emb in zip(chunks, embeddings_list):
            chunk.embedding = emb
            
        # 4. Store
        self.vector_store.add(chunks)
        logger.info(f"Ingestion complete: {len(chunks)} chunks stored from '{source}'")
        return len(chunks)

    async def query(self, question: str, top_k: int = 4) -> GenerateResponse:
        """Queries the vector store and generates an answer."""
        # 1. Embed Question
        question_embedding = self.embeddings.embed_text(question)
        
        # 2. Search (Fetch more if we have a reranker)
        fetch_k = top_k * 4 if self.reranker else top_k
        results = self.vector_store.search(question_embedding, top_k=fetch_k)
        logger.info(f"Retrieved {len(results)} initial results (fetch_k={fetch_k})")
        
        # 3. Rerank (Optional)
        if self.reranker and results:
            results = self.reranker.rerank(question, results, top_k=top_k)
            logger.info(f"Re-ranked to top {len(results)} results")
        else:
            results = results[:top_k]
            
        # 4. Construct Prompt
        context = "\n\n---\n\n".join([res.chunk.content for res in results])
        sources = [res.chunk.metadata for res in results]
        
        system_prompt = "You are a helpful assistant. Use the following context to answer the user's question. If you don't know the answer based on the context, say so."
        prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        
        # 5. Generate
        answer = await self.llm.generate(prompt, system_prompt=system_prompt)
        
        return GenerateResponse(answer=answer, sources=sources)

    async def query_stream(self, question: str, top_k: int = 4) -> AsyncGenerator[str, None]:
        """Streams the answer back."""
        question_embedding = self.embeddings.embed_text(question)
        fetch_k = top_k * 4 if self.reranker else top_k
        results = self.vector_store.search(question_embedding, top_k=fetch_k)
        
        if self.reranker and results:
            results = self.reranker.rerank(question, results, top_k=top_k)
        else:
            results = results[:top_k]
            
        context = "\n\n---\n\n".join([res.chunk.content for res in results])
        system_prompt = "You are a helpful assistant. Use the following context to answer the user's question."
        prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        
        async for chunk in self.llm.generate_stream(prompt, system_prompt=system_prompt):
            yield chunk
