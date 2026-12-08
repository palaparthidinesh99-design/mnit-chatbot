"""
Embedding Model Setup for RAG Pipeline
"""
from sentence_transformers import SentenceTransformer
from config.settings import EMBEDDING_MODEL


class LocalEmbeddings:
    """Wrapper around SentenceTransformer for normalized local embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of document strings into normalized embedding vectors."""
        if not texts:
            return []
        vectors = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Encode a single query string into a normalized embedding vector."""
        vector = self.model.encode(
            text, normalize_embeddings=True, convert_to_numpy=True
        )
        return vector.tolist()


def get_embeddings() -> LocalEmbeddings:
    """Initialize local sentence-transformer embeddings."""
    print(f"Initializing embedding model: {EMBEDDING_MODEL}")
    embeddings = LocalEmbeddings(model_name=EMBEDDING_MODEL, device="cpu")
    print("Embeddings loaded successfully.")
    return embeddings
