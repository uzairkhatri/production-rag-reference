import os
from .generation import ExtractiveGenerator

def build_generator():
    provider=os.getenv("RAG_GENERATOR_PROVIDER","local").lower()
    if provider=="local":
        return ExtractiveGenerator()
    if provider in {"semantic", "hybrid"}:
        directory = os.environ.get("RAG_QA_MODEL_DIR")
        if not directory:
            raise RuntimeError("RAG_QA_MODEL_DIR is required for model-backed generation")
        from .semantic import SemanticGenerator
        qa = SemanticGenerator(directory, float(os.getenv("RAG_MIN_QA_MARGIN", "0")))
        if provider == "hybrid":
            from .hybrid import HybridGenerator
            return HybridGenerator(qa)
        return qa
    if provider=="openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required when RAG_GENERATOR_PROVIDER=openai")
        from .openai_adapter import OpenAIGenerator
        return OpenAIGenerator()
    raise ValueError(f"Unsupported RAG_GENERATOR_PROVIDER: {provider}")


def build_search():
    from .reranking import LexicalReranker
    from .retrieval import InMemoryHybridRetriever

    mode = os.getenv("RAG_SEARCH", "local").lower()
    if mode == "local":
        return InMemoryHybridRetriever(), LexicalReranker()
    if mode == "bm25":
        from .bm25 import BM25Search
        from .dense import PreserveOrder
        return BM25Search(), PreserveOrder()
    if mode not in {"dense", "fusion", "rerank"}:
        raise ValueError(f"Unsupported RAG_SEARCH: {mode}")
    from .dense import DenseSearch, EmbeddingSearch, Encoder, PreserveOrder
    root = os.environ.get("RAG_EMBED_DIR")
    rank = os.environ.get("RAG_RANK_DIR")
    threshold = os.environ.get("RAG_MIN_LOGIT")
    if not root or (mode == "rerank" and not rank):
        raise RuntimeError("Set RAG_EMBED_DIR and, for rerank mode, RAG_RANK_DIR")
    if threshold is not None and mode != "rerank":
        raise ValueError("RAG_MIN_LOGIT requires RAG_SEARCH=rerank")
    if mode == "dense":
        return EmbeddingSearch(Encoder(root, 256)), PreserveOrder()
    reranker = Encoder(rank, 384) if mode == "rerank" else None
    return DenseSearch(Encoder(root, 256), reranker,
                       float(threshold) if threshold is not None else None), PreserveOrder()
