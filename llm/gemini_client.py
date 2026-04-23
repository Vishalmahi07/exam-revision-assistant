import os
import json
import time
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from dotenv import load_dotenv

load_dotenv()

# Models to try in order if one hits quota limits
FALLBACK_MODELS = [
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-1.5-flash-8b",
    "gemini-1.5-flash-latest",
]


def get_gemini_model():
    """Configure and return the Gemini model."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Please set it in your .env file.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(FALLBACK_MODELS[0])


def _call_with_fallback(prompt: str, model) -> str:
    """Try generating content, falling back to other models if quota is exceeded."""
    api_key = os.getenv("GEMINI_API_KEY")
    genai.configure(api_key=api_key)

    # First try the provided model
    try:
        response = model.generate_content(prompt)
        return response.text
    except ResourceExhausted:
        pass

    # Try fallback models
    for model_name in FALLBACK_MODELS:
        try:
            fallback = genai.GenerativeModel(model_name)
            response = fallback.generate_content(prompt)
            return response.text
        except ResourceExhausted:
            time.sleep(2)  # brief pause before trying next
            continue

    raise ResourceExhausted(
        "All Gemini models have hit their free-tier quota limits. "
        "Please wait a few minutes and try again, or enable billing at "
        "https://ai.google.dev/gemini-api/docs/rate-limits"
    )


def generate_revision_plan(context: str, model) -> dict:
    """Ask Gemini to generate a structured revision plan from context."""
    prompt = f"""You are an expert study coach. Based on the following study notes, create a structured revision plan.

STUDY NOTES:
{context}

Return ONLY a valid JSON object in this exact format (no markdown, no backticks):
{{
  "subject": "subject name inferred from notes",
  "total_days": <number between 3-10 based on content volume>,
  "plan": [
    {{
      "day": 1,
      "focus": "main topic for this day",
      "duration": "estimated study time e.g. 2 hours",
      "subtopics": ["subtopic 1", "subtopic 2", "subtopic 3"],
      "study_tip": "one specific tip for this day's material"
    }}
  ]
}}

Make the plan realistic. Decide the number of days based on how much content there is."""

    text = _call_with_fallback(prompt, model)
    return _parse_json_response(text)


def generate_flashcards(context: str, model) -> dict:
    """Ask Gemini to generate flashcards from context."""
    prompt = f"""You are an expert tutor. Based on the following study notes, create flashcards for the most important concepts.

STUDY NOTES:
{context}

Return ONLY a valid JSON object in this exact format (no markdown, no backticks):
{{
  "flashcards": [
    {{
      "id": 1,
      "front": "term or concept (keep it short)",
      "back": "clear and concise explanation (2-3 sentences max)"
    }}
  ]
}}

Generate 12-15 flashcards. Cover the most important terms, definitions, and concepts."""

    text = _call_with_fallback(prompt, model)
    return _parse_json_response(text)


def generate_quiz(context: str, model) -> dict:
    """Ask Gemini to generate a mixed quiz from context."""
    prompt = f"""You are an expert examiner. Based on the following study notes, create a quiz with a mix of MCQ and True/False questions.

STUDY NOTES:
{context}

Return ONLY a valid JSON object in this exact format (no markdown, no backticks):
{{
  "quiz": [
    {{
      "id": 1,
      "type": "mcq",
      "question": "question text here",
      "options": {{
        "A": "option text",
        "B": "option text",
        "C": "option text",
        "D": "option text"
      }},
      "correct_answer": "A",
      "explanation": "brief explanation of why this is correct"
    }},
    {{
      "id": 2,
      "type": "truefalse",
      "question": "True or False: statement here",
      "options": {{
        "A": "True",
        "B": "False"
      }},
      "correct_answer": "A",
      "explanation": "brief explanation"
    }}
  ]
}}

Generate 10 questions total: 6 MCQ and 4 True/False. Questions should test understanding, not just recall."""

    text = _call_with_fallback(prompt, model)
    return _parse_json_response(text)


def _parse_json_response(text: str) -> dict:
    """Clean and parse JSON from Gemini response."""
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1])  # remove first and last lines
    cleaned = cleaned.strip()
    return json.loads(cleaned)
