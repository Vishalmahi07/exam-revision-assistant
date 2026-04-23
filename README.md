# 📚 Exam Revision Assistant

An AI-powered exam revision tool built with **Streamlit**, **Google Gemini**, and **RAG (Retrieval-Augmented Generation)**.

Upload any PDF (lecture notes, syllabus, textbook chapter) and instantly get:
- 📅 A structured day-by-day **Revision Plan**
- 🃏 Interactive **Flashcards**
- 📝 A mixed **MCQ + True/False Quiz** with scoring

---

## 🗂️ Project Structure

```
exam-revision-assistant/
├── app.py                  ← Main Streamlit application
├── rag/
│   ├── pdf_processor.py    ← Extract text from PDF + chunk it
│   ├── embedder.py         ← Embed chunks using sentence-transformers + FAISS
│   └── retriever.py        ← Query FAISS for relevant chunks
├── llm/
│   └── gemini_client.py    ← Call Gemini API with retrieved context
├── utils/
│   └── formatters.py       ← Render plan, flashcards, quiz in Streamlit
├── requirements.txt
└── .env                    ← Your Gemini API key goes here
```

---

## 🚀 Setup & Run

### Step 1 — Clone / download the project
```bash
cd exam-revision-assistant
```

### Step 2 — Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Get your Gemini API key (free)
1. Go to https://aistudio.google.com/app/apikey
2. Click **Create API Key**
3. Copy the key

### Step 5 — Add your API key
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_key_here
```
Or you can paste the key directly in the app sidebar.

### Step 6 — Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 🧠 How RAG Works Here

```
PDF Upload
    ↓
Extract text (PyMuPDF)
    ↓
Split into 500-word chunks with 100-word overlap
    ↓
Embed each chunk (sentence-transformers: all-MiniLM-L6-v2)
    ↓
Store embeddings in FAISS vector index
    ↓
When generating content:
  Query → FAISS similarity search → top 5 relevant chunks
    ↓
Relevant chunks + prompt → Gemini API
    ↓
Structured JSON response rendered in Streamlit
```

---

## 📦 Libraries Used

| Library | Purpose |
|---|---|
| `streamlit` | Frontend UI |
| `google-generativeai` | Gemini 1.5 Flash LLM |
| `sentence-transformers` | Local text embeddings |
| `faiss-cpu` | Vector similarity search |
| `PyMuPDF` | PDF text extraction |
| `python-dotenv` | Load API key from .env |
