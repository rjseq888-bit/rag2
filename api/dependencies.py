from typing import Optional
import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from rag.core.interfaces import IVectorStore, ILLMProvider, IEmbeddingProvider, ITextSplitter, IReranker
from rag.providers.splitters.recursive_character import RecursiveCharacterTextSplitter
from rag.providers.vector_stores.chroma_store import ChromaVectorStore
from rag.pipeline.engine import RAGEngine

class Settings(BaseSettings):
    LLM_PROVIDER: str = "openai" # "openai", "anthropic", or "azure"
    EMBEDDING_PROVIDER: str = "openai" # "openai" or "azure"
    
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    
    # Azure Config
    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_API_VERSION: str = "2024-02-01"
    AZURE_OPENAI_LLM_DEPLOYMENT: str = "gpt-4"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = "text-embedding-ada-002"
    
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    
    # Reranker Config
    USE_RERANKER: bool = False
    
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()

# Singletons for providers
_vector_store = None
_embeddings = None
_text_splitter = None
_llm = None
_reranker = None

def get_vector_store() -> IVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = ChromaVectorStore(persist_directory=settings.CHROMA_PERSIST_DIR)
    return _vector_store

def get_embeddings() -> IEmbeddingProvider:
    global _embeddings
    if _embeddings is None:
        provider = settings.EMBEDDING_PROVIDER.lower()
        if provider == "openai":
            from rag.providers.embeddings.openai_embeddings import OpenAIEmbeddings
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set.")
            _embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)
        elif provider == "azure":
            from rag.providers.embeddings.azure_openai_embeddings import AzureOpenAIEmbeddings
            if not settings.AZURE_OPENAI_API_KEY or not settings.AZURE_OPENAI_ENDPOINT:
                raise ValueError("Azure OpenAI credentials are not fully set.")
            _embeddings = AzureOpenAIEmbeddings(
                api_key=settings.AZURE_OPENAI_API_KEY,
                azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
                api_version=settings.AZURE_OPENAI_API_VERSION,
                azure_deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
            )
        else:
            raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider}")
    return _embeddings

def get_text_splitter() -> ITextSplitter:
    global _text_splitter
    if _text_splitter is None:
        _text_splitter = RecursiveCharacterTextSplitter()
    return _text_splitter

def get_llm() -> ILLMProvider:
    global _llm
    if _llm is None:
        provider = settings.LLM_PROVIDER.lower()
        if provider == "openai":
            from rag.providers.llms.openai_llm import OpenAILLM
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set for OpenAI LLM.")
            _llm = OpenAILLM(api_key=settings.OPENAI_API_KEY)
        elif provider == "anthropic":
            from rag.providers.llms.anthropic_llm import AnthropicLLM
            if not settings.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY is not set for Anthropic LLM.")
            _llm = AnthropicLLM(api_key=settings.ANTHROPIC_API_KEY)
        elif provider == "azure":
            from rag.providers.llms.azure_openai_llm import AzureOpenAILLM
            if not settings.AZURE_OPENAI_API_KEY or not settings.AZURE_OPENAI_ENDPOINT:
                raise ValueError("Azure OpenAI credentials are not fully set.")
            _llm = AzureOpenAILLM(
                api_key=settings.AZURE_OPENAI_API_KEY,
                azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
                api_version=settings.AZURE_OPENAI_API_VERSION,
                azure_deployment=settings.AZURE_OPENAI_LLM_DEPLOYMENT
            )
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
    return _llm

def get_reranker() -> Optional[IReranker]:
    global _reranker
    if _reranker is None and settings.USE_RERANKER:
        from rag.providers.rerankers.sentence_transformer_reranker import SentenceTransformerReranker
        _reranker = SentenceTransformerReranker()
    return _reranker

def get_rag_engine() -> RAGEngine:
    """Dependency injection for FastAPI."""
    return RAGEngine(
        llm=get_llm(),
        embeddings=get_embeddings(),
        vector_store=get_vector_store(),
        text_splitter=get_text_splitter(),
        reranker=get_reranker()
    )
