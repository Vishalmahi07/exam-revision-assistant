import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Tuple

# Load a small, fast embedding model (downloads once, cached after)
MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedder() -> SentenceTransformer:
    """Load the sentence transformer model."""
    return SentenceTransformer(MODEL_NAME)


def build_faiss_index(chunks: List[str], embedder: SentenceTransformer) -> Tuple[faiss.Index, np.ndarray]:
    """
    Embed all chunks and store them in a FAISS index.
    Returns the FAISS index and the embeddings array.
    """
    print(f"Embedding {len(chunks)} chunks...")
    embeddings = embedder.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # Build an inner-product index (cosine similarity after normalization)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, embeddings
