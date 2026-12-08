"""rag 包：嵌入、生成、向量库、混合检索、问答链。"""

from rag.chain import Answer, Conversation, RAGChain
from rag.embeddings import EmbeddingBackend, HashEmbeddings, OllamaEmbeddings, build_embedding_backend
from rag.llm import ExtractiveFakeLLM, LLMBackend, OllamaLLM, build_llm_backend
from rag.retriever import HybridRetriever, RetrieveResult
from rag.store import Hit, SyncReport, VectorStore

__all__ = [
    "Answer",
    "Conversation",
    "RAGChain",
    "EmbeddingBackend",
    "HashEmbeddings",
    "OllamaEmbeddings",
    "build_embedding_backend",
    "ExtractiveFakeLLM",
    "LLMBackend",
    "OllamaLLM",
    "build_llm_backend",
    "HybridRetriever",
    "RetrieveResult",
    "Hit",
    "SyncReport",
    "VectorStore",
]
