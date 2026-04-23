import os
import fitz  # PyMuPDF
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --------------------------------------------------------------------------
# 1. Extract raw text from a PDF file
# --------------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    """Opens a PDF and returns all its text as a single string."""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()
    return full_text


# --------------------------------------------------------------------------
# 2. Split text into overlapping chunks
#    - chunk_size : how many characters per chunk
#    - chunk_overlap: how many characters repeat between adjacent chunks
#      (helps Gemini not miss context that sits on a boundary)
# --------------------------------------------------------------------------
def split_text_into_chunks(text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    return chunks


# --------------------------------------------------------------------------
# 3. Build a ChromaDB vector store from the chunks
#    - Each chunk is embedded (converted to a vector of numbers) using Gemini
#    - ChromaDB stores those vectors so we can search them later
# --------------------------------------------------------------------------
def build_vector_store(chunks: list[str], collection_name: str = "exam_notes"):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GEMINI_API_KEY,
    )

    # In-memory ChromaDB client (no disk writes needed)
    client = chromadb.Client()

    # Delete old collection if it exists (fresh start on every upload)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(collection_name)

    # Embed all chunks and add to the collection
    embedded_chunks = embeddings.embed_documents(chunks)

    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=embedded_chunks,
        documents=chunks,
    )

    return collection, embeddings


# --------------------------------------------------------------------------
# 4. Retrieve the most relevant chunks for a given query
#    - The query is embedded and compared against stored chunk vectors
#    - Returns the top-k most similar chunks as a single context string
# --------------------------------------------------------------------------
def retrieve_context(query: str, collection, embeddings, top_k: int = 5) -> str:
    query_vector = embeddings.embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
    )

    # Join the retrieved chunk texts into one context block
    context_chunks = results["documents"][0]
    context = "\n\n---\n\n".join(context_chunks)
    return context


# --------------------------------------------------------------------------
# 5. One-shot pipeline: PDF path → (collection, embeddings, raw_text)
# --------------------------------------------------------------------------
def ingest_pdf(pdf_path: str):
    text = extract_text_from_pdf(pdf_path)
    chunks = split_text_into_chunks(text)
    collection, embeddings = build_vector_store(chunks)
    return collection, embeddings, text
