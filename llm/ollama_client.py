import json
import requests

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:3b"


def get_ollama_model():
    """Check Ollama is running and the model is available."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        if not any(OLLAMA_MODEL in m for m in models):
            raise ValueError(
                f"Model '{OLLAMA_MODEL}' is not pulled yet. "
                f"Run: ollama pull {OLLAMA_MODEL}"
            )
        return OLLAMA_MODEL
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Ollama is not running. Please open the Ollama app or run `ollama serve` in your terminal."
        )


def _chat(prompt: str, model: str = OLLAMA_MODEL) -> str:
    """Send a prompt to Ollama and return the response text."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.3},
    }
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def generate_revision_plan(context: str, model: str) -> dict:
    """Ask Ollama to generate a structured revision plan from context."""
    prompt = f"""You are an expert study coach. Based on the following study notes, create a structured revision plan.

STUDY NOTES:
{context}

Return ONLY a valid JSON object in this exact format (no markdown, no backticks, no extra text):
{{
  "subject": "subject name inferred from notes",
  "total_days": 5,
  "plan": [
    {{
      "day": 1,
      "focus": "main topic for this day",
      "duration": "2 hours",
      "subtopics": ["subtopic 1", "subtopic 2", "subtopic 3"],
      "study_tip": "one specific tip for this day"
    }}
  ]
}}

Make the plan realistic. Choose total_days (3-10) based on content volume."""

    text = _chat(prompt, model)
    return _parse_json_response(text)


def generate_flashcards(context: str, model: str) -> dict:
    """Ask Ollama to generate flashcards from context."""
    prompt = f"""You are an expert tutor. Based on the following study notes, create flashcards for the most important concepts.

STUDY NOTES:
{context}

Return ONLY a valid JSON object in this exact format (no markdown, no backticks, no extra text):
{{
  "flashcards": [
    {{
      "id": 1,
      "front": "term or concept",
      "back": "clear concise explanation (2-3 sentences)"
    }}
  ]
}}

Generate 12-15 flashcards covering the most important terms, definitions, and concepts."""

    text = _chat(prompt, model)
    return _parse_json_response(text)


def generate_quiz(context: str, model: str) -> dict:
    """Ask Ollama to generate a mixed quiz from context."""
    prompt = f"""You are an expert examiner. Based on the following study notes, create a quiz with MCQ and True/False questions.

STUDY NOTES:
{context}

Return ONLY a valid JSON object in this exact format (no markdown, no backticks, no extra text):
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
      "explanation": "brief explanation"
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

Generate 10 questions total: 6 MCQ and 4 True/False."""

    text = _chat(prompt, model)
    return _parse_json_response(text)


def _parse_json_response(text: str) -> dict:
    """Clean and parse JSON from Ollama response."""
    cleaned = text.strip()
    # Strip markdown code fences if present
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1])
    cleaned = cleaned.strip()
    return json.loads(cleaned)
