"""Embedding service wrapper."""

from typing import List, Union

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False


class EmbeddingService:
    """Local embedding service backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        """
        Args:
            model_name: Embedding model name.
            device: Runtime device (`cpu` or `cuda`).
        """
        if not ST_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )

        self.model = SentenceTransformer(model_name, device=device)
        # v0.1.4 patch: use get_embedding_dimension (the new name) and
        # fall back to the deprecated method when running against an
        # older sentence-transformers that doesn't have the new method
        # yet. Avoids the FutureWarning on every .asi-evolve run.
        dim_getter = getattr(self.model, "get_embedding_dimension", None)
        if dim_getter is None:
            dim_getter = self.model.get_sentence_embedding_dimension
        self.dimension = dim_getter()

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode text into embedding vectors.

        Args:
            texts: A single string or a list of strings.
            normalize: Whether to L2-normalize embeddings.

        Returns:
            Array of shape `(n, dimension)`.
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )

        return np.array(embeddings, dtype=np.float32)

    def get_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.dimension
