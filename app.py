import streamlit as st
import os
from dotenv import load_dotenv

from rag.pdf_processor import extract_text_from_pdf, chunk_text
from rag.embedder import load_embedder, build_faiss_index
from rag.retriever import get_context_for_topic
from llm.ollama_client import get_ollama_model, generate_revision_plan, generate_flashcards, generate_quiz
from utils.formatters import render_revision_plan, render_flashcards, render_quiz

load_dotenv()

st.set_page_config(
    page_title="Exam Revision Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Exam Revision Assistant")
st.markdown("Upload your notes or syllabus PDFs — get a revision plan, flashcards, and a quiz powered by RAG + Ollama (local AI).")

with st.sidebar:
    st.header("⚙️ Settings")
    st.info("🦙 Using **Ollama** (local AI) — no API key needed!", icon="✅")

    st.divider()
    st.header("📄 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose your notes or syllabus",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs — lecture notes, syllabus, past papers, etc."
    )

    st.divider()
    st.markdown("**How it works (RAG)**")
    st.markdown("""
1. 📄 PDF text is extracted
2. ✂️ Text is split into chunks
3. 🔢 Chunks are embedded into vectors
4. 🗃️ Stored in a FAISS vector database
5. 🔍 Relevant chunks retrieved per query
6. 🦙 Ollama (llama3.2) generates output locally
    """)

for key in ["chunks", "faiss_index", "embedder", "ollama_model",
            "plan_data", "flashcard_data", "quiz_data", "processed_file"]:
    if key not in st.session_state:
        st.session_state[key] = None

if uploaded_files:
    # Build a stable ID from the sorted set of uploaded files
    file_id = "|".join(sorted(f.name + str(f.size) for f in uploaded_files))
    if st.session_state.processed_file != file_id:
        with st.spinner(f"📖 Reading and indexing {len(uploaded_files)} PDF(s)..."):
            try:
                combined_text = ""
                for f in uploaded_files:
                    pdf_bytes = f.read()
                    text = extract_text_from_pdf(pdf_bytes)
                    combined_text += f"\n\n=== {f.name} ===\n\n" + text

                if len(combined_text.strip()) < 100:
                    st.error("The PDF(s) appear to have very little text. Please try text-based PDFs.")
                    st.stop()

                chunks = chunk_text(combined_text, chunk_size=500, overlap=100)
                st.session_state.chunks = chunks
                if st.session_state.embedder is None:
                    st.session_state.embedder = load_embedder()
                index, _ = build_faiss_index(chunks, st.session_state.embedder)
                st.session_state.faiss_index = index
                st.session_state.ollama_model = get_ollama_model()
                st.session_state.plan_data = None
                st.session_state.flashcard_data = None
                st.session_state.quiz_data = None
                st.session_state.processed_file = file_id
                names = ", ".join(f.name for f in uploaded_files)
                st.success(f"✅ {len(uploaded_files)} PDF(s) indexed! {len(chunks)} chunks from: {names}")
            except ValueError as e:
                st.error(str(e))
                st.stop()
            except Exception as e:
                st.error(f"Error processing PDF(s): {e}")
                st.stop()
    else:
        names = ", ".join(f.name for f in uploaded_files)
        st.success(f"✅ Already indexed — {len(st.session_state.chunks)} chunks from: {names}")

if st.session_state.chunks is not None:
    st.markdown("---")
    st.subheader("🚀 Generate Study Materials")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📅 Generate Revision Plan", use_container_width=True, type="primary"):
            with st.spinner("Generating revision plan..."):
                context = get_context_for_topic(
                    "main topics chapters overview structure",
                    st.session_state.chunks,
                    st.session_state.faiss_index,
                    st.session_state.embedder
                )
                st.session_state.plan_data = generate_revision_plan(context, st.session_state.ollama_model)

    with col2:
        if st.button("🃏 Generate Flashcards", use_container_width=True, type="primary"):
            with st.spinner("Generating flashcards..."):
                context = get_context_for_topic(
                    "key terms definitions concepts vocabulary",
                    st.session_state.chunks,
                    st.session_state.faiss_index,
                    st.session_state.embedder
                )
                st.session_state.flashcard_data = generate_flashcards(context, st.session_state.ollama_model)
                st.session_state.fc_index = 0
                st.session_state.fc_flipped = False

    with col3:
        if st.button("📝 Generate Quiz", use_container_width=True, type="primary"):
            with st.spinner("Generating quiz..."):
                context = get_context_for_topic(
                    "important facts questions answers exam topics",
                    st.session_state.chunks,
                    st.session_state.faiss_index,
                    st.session_state.embedder
                )
                st.session_state.quiz_data = generate_quiz(context, st.session_state.ollama_model)
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submitted = False

if any([st.session_state.plan_data, st.session_state.flashcard_data, st.session_state.quiz_data]):
    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📅 Revision Plan", "🃏 Flashcards", "📝 Quiz"])
    with tab1:
        if st.session_state.plan_data:
            render_revision_plan(st.session_state.plan_data)
        else:
            st.info("Click **Generate Revision Plan** above to create your study schedule.")
    with tab2:
        if st.session_state.flashcard_data:
            render_flashcards(st.session_state.flashcard_data)
        else:
            st.info("Click **Generate Flashcards** above to create your flashcards.")
    with tab3:
        if st.session_state.quiz_data:
            render_quiz(st.session_state.quiz_data)
        else:
            st.info("Click **Generate Quiz** above to start a quiz.")
elif st.session_state.chunks is None:
    st.info("👈 Upload a PDF from the sidebar to get started.")
