import os
from .generation import ExtractiveGenerator

def build_generator():
    provider=os.getenv("RAG_GENERATOR_PROVIDER","local").lower()
    if provider=="local":
        return ExtractiveGenerator()
    if provider == "semantic":
        directory = os.environ.get("RAG_QA_MODEL_DIR")
        if not directory:
            raise RuntimeError("RAG_QA_MODEL_DIR is required for the semantic generator")
        from .semantic import SemanticGenerator
        return SemanticGenerator(directory)
    if provider=="openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required when RAG_GENERATOR_PROVIDER=openai")
        from .openai_adapter import OpenAIGenerator
        return OpenAIGenerator()
    raise ValueError(f"Unsupported RAG_GENERATOR_PROVIDER: {provider}")
