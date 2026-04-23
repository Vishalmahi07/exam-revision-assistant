import os
import json
import google.generativeai as genai
from rag_engine import retrieve_context
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

MODEL = genai.GenerativeModel("gemini-1.5-flash")


# --------------------------------------------------------------------------
# Helper: ask Gemini and parse JSON back safely
# --------------------------------------------------------------------------
def _ask_gemini(prompt: str) -> dict | list:
    response = MODEL.generate_content(prompt)
    raw = response.text.strip()

    # Strip markdown code fences if Gemini wraps in ```json ... ```
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)


# --------------------------------------------------------------------------
# 1. Generate Revision Plan
#    RAG query: "main topics and subtopics covered in these notes"
# --------------------------------------------------------------------------
def generate_revision_plan(collection, embeddings) -> list[dict]:
    context = retrieve_context(
        "main topics, chapters, and subtopics covered in these notes",
        collection,
        embeddings,
        top_k=6,
    )

    prompt = f"""
You are an expert exam coach. Using ONLY the study notes provided below, create a structured
day-by-day revision plan.

STUDY NOTES (retrieved context):
{context}

Return a JSON array (no markdown, no extra text) where each item represents one day:
[
  {{
    "day": 1,
    "focus": "Topic name",
    "duration": "2 hours",
    "topics": ["subtopic 1", "subtopic 2", "subtopic 3"],
    "tip": "One practical study tip for this day"
  }}
]

Rules:
- Decide the number of days based on content volume (minimum 3, maximum 10).
- Cover all major topics across the days.
- Keep tips concise and actionable.
- Return ONLY the JSON array, nothing else.
"""
    return _ask_gemini(prompt)


# --------------------------------------------------------------------------
# 2. Generate Flashcards
#    RAG query: "key terms, definitions, and important concepts"
# --------------------------------------------------------------------------
def generate_flashcards(collection, embeddings) -> list[dict]:
    context = retrieve_context(
        "key terms, definitions, formulas, and important concepts",
        collection,
        embeddings,
        top_k=6,
    )

    prompt = f"""
You are an exam flashcard creator. Using ONLY the study notes below, generate 12-15 flashcards.

STUDY NOTES (retrieved context):
{context}

Return a JSON array (no markdown, no extra text):
[
  {{
    "front": "Term or concept (keep it short)",
    "back": "Clear, concise explanation or definition"
  }}
]

Rules:
- Cover the most important and exam-relevant concepts.
- Front side: one term, concept, or short question.
- Back side: explanation in 1-3 sentences maximum.
- Return ONLY the JSON array, nothing else.
"""
    return _ask_gemini(prompt)


# --------------------------------------------------------------------------
# 3. Generate Quiz
#    RAG query: "facts, principles, and concepts that can be tested"
# --------------------------------------------------------------------------
def generate_quiz(collection, embeddings) -> list[dict]:
    context = retrieve_context(
        "facts, principles, processes, and concepts that can be tested in an exam",
        collection,
        embeddings,
        top_k=7,
    )

    prompt = f"""
You are an exam question setter. Using ONLY the study notes below, generate 8-10 quiz questions.

STUDY NOTES (retrieved context):
{context}

Return a JSON array (no markdown, no extra text). Mix MCQ and True/False questions:

For MCQ:
{{
  "type": "mcq",
  "question": "Question text here?",
  "options": ["A) option one", "B) option two", "C) option three", "D) option four"],
  "answer": "A",
  "explanation": "Brief explanation of why this answer is correct."
}}

For True/False:
{{
  "type": "tf",
  "question": "True or False: statement here.",
  "options": ["A) True", "B) False"],
  "answer": "A",
  "explanation": "Brief explanation."
}}

Rules:
- At least 5 MCQ and at least 2 True/False.
- Questions must be answerable from the provided notes only.
- Explanations must be concise (1-2 sentences).
- Return ONLY the JSON array, nothing else.
"""
    return _ask_gemini(prompt)


# --------------------------------------------------------------------------
# 4. Answer a free-form question using RAG
# --------------------------------------------------------------------------
def answer_question(question: str, collection, embeddings) -> str:
    context = retrieve_context(question, collection, embeddings, top_k=5)

    prompt = f"""
You are a helpful study assistant. Answer the student's question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in your notes."

CONTEXT FROM NOTES:
{context}

STUDENT QUESTION:
{question}

Give a clear, concise answer in 2-4 sentences.
"""
    response = MODEL.generate_content(prompt)
    return response.text.strip()
