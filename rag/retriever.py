import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List


def retrieve_relevant_chunks(
    query: str,
    chunks: List[str],
    index: faiss.Index,
    embedder: SentenceTransformer,
    top_k: int = 5
) -> List[str]:
    """
    Given a query, find the top_k most relevant chunks using FAISS similarity search.
    """
    # Embed the query
    query_embedding = embedder.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")
    faiss.normalize_L2(query_embedding)

    # Search the index
    distances, indices = index.search(query_embedding, top_k)

    # Return the matching chunks
    relevant_chunks = [chunks[i] for i in indices[0] if i < len(chunks)]
    return relevant_chunks


def get_context_for_topic(topic: str, chunks: List[str], index: faiss.Index, embedder: SentenceTransformer) -> str:
    """
    Get a single context string of the most relevant chunks for a topic.
    Used to feed into the LLM prompt.
    """
    relevant = retrieve_relevant_chunks(topic, chunks, index, embedder, top_k=5)
    return "\n\n---\n\n".join(relevant)
