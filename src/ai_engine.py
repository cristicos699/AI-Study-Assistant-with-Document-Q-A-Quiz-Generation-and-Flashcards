from __future__ import annotations

import json
import os
import re

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency by design
    OpenAI = None

from src.study_engine import LocalStudyEngine, StudyEngine
from src.utils import dedupe_preserve_order, shorten_text


DEFAULT_MODEL = "gpt-4.1-mini"


def ai_mode_is_configured(api_key: str | None = None) -> bool:
    """
    Check whether an API key is available for the optional AI-powered mode.
    """
    return bool((api_key or os.getenv("OPENAI_API_KEY", "")).strip())


class AIStudyEngine(StudyEngine):
    """
    Optional AI-backed engine that builds on the local preprocessing pipeline.
    """

    mode_name = "ai"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        if OpenAI is None:
            raise RuntimeError(
                "The optional 'openai' package is not installed. Install requirements.txt to enable AI mode."
            )

        resolved_api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_api_key:
            raise RuntimeError("No API key was provided for AI mode.")

        self.client = OpenAI(api_key=resolved_api_key)
        self.model = (model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)).strip() or DEFAULT_MODEL
        self.local_engine = LocalStudyEngine()

    def analyze_text(self, text: str) -> dict:
        """
        Reuse the strong local preprocessing pipeline before optional AI generation.
        """
        analysis = self.local_engine.analyze_text(text)
        analysis["mode"] = self.mode_name
        return analysis

    def _call_json_mode(self, task_name: str, prompt: str, max_output_tokens: int = 1400):
        """
        Call the Responses API and parse a JSON object or array from the text output.
        """
        response = self.client.responses.create(
            model=self.model,
            instructions=(
                "You are an academic study assistant. Use only the provided document content. "
                "Return only valid JSON without markdown fences or extra commentary."
            ),
            input=prompt,
            max_output_tokens=max_output_tokens,
        )
        output_text = getattr(response, "output_text", "") or ""
        parsed = self._parse_json_text(output_text)

        if parsed is None:
            raise RuntimeError(f"{task_name} did not return valid JSON.")

        return parsed

    def _parse_json_text(self, text: str):
        """
        Parse model output into JSON, with a small cleanup fallback.
        """
        candidate = text.strip()
        candidate = re.sub(r"^```json\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"^```\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)

        for attempt in (candidate, self._extract_json_block(candidate)):
            if not attempt:
                continue
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

        return None

    def _extract_json_block(self, text: str) -> str:
        """
        Extract the first JSON-looking object or array from a response string.
        """
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        return match.group(1) if match else ""

    def _document_excerpt(self, analysis: dict, max_chars: int = 12000) -> str:
        """
        Limit the document portion sent to the AI model so the prompt stays manageable.
        """
        return analysis.get("text", "")[:max_chars]

    def _ensure_object(self, payload, task_name: str) -> dict:
        """
        Require a JSON object payload for tasks that expect one.
        """
        if not isinstance(payload, dict):
            raise RuntimeError(f"{task_name} returned an unexpected JSON shape.")
        return payload

    def _ensure_list(self, payload, task_name: str, key: str | None = None) -> list:
        """
        Require a JSON list payload, with an optional fallback key lookup.
        """
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and key and isinstance(payload.get(key), list):
            return payload[key]
        raise RuntimeError(f"{task_name} returned an unexpected JSON shape.")

    def _hint_topics(self, analysis: dict) -> list[str]:
        """
        Reuse local topics as optional hints for the AI mode.
        """
        return [topic["label"] for topic in analysis.get("topics", [])[:6]]

    def _hint_facts(self, analysis: dict) -> list[str]:
        """
        Reuse local fact summaries as optional hints for the AI mode.
        """
        return [fact["summary"] for fact in analysis.get("facts", [])[:6]]

    def generate_summary(self, analysis: dict, max_key_ideas: int = 4) -> dict:
        """
        Generate a higher-quality structured summary from the uploaded notes.
        """
        prompt = f"""
Task: Create a clean study summary from the uploaded notes.

Rules:
- Use only the document content.
- Make the overview short, clear, and useful for studying.
- Avoid copying long raw sentences unless necessary.
- Return 4 to 6 high-quality key topics.
- Return up to {max_key_ideas} key ideas.
- Return 3 to 4 non-repetitive study takeaways.

Return JSON with this shape:
{{
  "overview": "string",
  "key_topics": ["string"],
  "key_ideas": ["string"],
  "study_takeaways": ["string"]
}}

Local topic hints:
{json.dumps(self._hint_topics(analysis), ensure_ascii=True)}

Local fact hints:
{json.dumps(self._hint_facts(analysis), ensure_ascii=True)}

Document:
{self._document_excerpt(analysis)}
"""
        parsed = self._ensure_object(
            self._call_json_mode("Summary generation", prompt),
            "Summary generation",
        )

        return {
            "overview": shorten_text(str(parsed.get("overview", "")).strip(), max_chars=320),
            "key_topics": dedupe_preserve_order([str(item).strip() for item in parsed.get("key_topics", []) if str(item).strip()])[:6],
            "key_ideas": dedupe_preserve_order([str(item).strip() for item in parsed.get("key_ideas", []) if str(item).strip()])[:max_key_ideas],
            "study_takeaways": dedupe_preserve_order(
                [str(item).strip() for item in parsed.get("study_takeaways", []) if str(item).strip()]
            )[:4],
        }

    def generate_quiz_questions(self, analysis: dict, num_questions: int = 5) -> dict:
        """
        Generate study questions using the AI-powered mode.
        """
        prompt = f"""
Task: Create study quiz questions from the document.

Rules:
- Use only information supported by the document.
- Produce exactly {num_questions} short-answer questions when possible.
- Produce exactly {num_questions} multiple-choice questions when possible.
- Multiple-choice options must be plausible and only one option should be correct.
- Keep answers concise and useful for studying.

Return JSON with this shape:
{{
  "short_answer": [
    {{"question": "string", "answer": "string", "support": "string"}}
  ],
  "multiple_choice": [
    {{
      "question": "string",
      "options": ["string", "string", "string", "string"],
      "answer": "string",
      "support": "string"
    }}
  ]
}}

Local fact hints:
{json.dumps(self._hint_facts(analysis), ensure_ascii=True)}

Document:
{self._document_excerpt(analysis)}
"""
        parsed = self._ensure_object(
            self._call_json_mode("Quiz generation", prompt, max_output_tokens=1800),
            "Quiz generation",
        )

        short_answer = []
        for item in parsed.get("short_answer", [])[:num_questions]:
            short_answer.append(
                {
                    "question": str(item.get("question", "")).strip(),
                    "answer": str(item.get("answer", "")).strip(),
                    "support": str(item.get("support", "")).strip(),
                }
            )

        multiple_choice = []
        for index, item in enumerate(parsed.get("multiple_choice", [])[:num_questions]):
            options = [str(option).strip() for option in item.get("options", []) if str(option).strip()]
            if len(options) < 4:
                continue
            multiple_choice.append(
                {
                    "question": str(item.get("question", "")).strip(),
                    "options": options[:4],
                    "answer": str(item.get("answer", "")).strip(),
                    "support": str(item.get("support", "")).strip(),
                    "question_id": f"ai-mcq-{index}",
                }
            )

        return {
            "short_answer": short_answer,
            "multiple_choice": multiple_choice,
        }

    def generate_flashcards(self, analysis: dict, max_cards: int = 6) -> list[dict]:
        """
        Generate cleaner revision flashcards using the AI-powered mode.
        """
        prompt = f"""
Task: Create revision flashcards from the document.

Rules:
- Use only information supported by the document.
- Create up to {max_cards} flashcards.
- Make the front a clear study question.
- Make the back a concise answer, not a copied paragraph.
- Include a short supporting excerpt from the notes.

Return JSON as a list of objects:
[
  {{
    "front": "string",
    "back": "string",
    "focus_term": "string",
    "evidence": "string"
  }}
]

Local fact hints:
{json.dumps(self._hint_facts(analysis), ensure_ascii=True)}

Document:
{self._document_excerpt(analysis)}
"""
        parsed = self._ensure_list(
            self._call_json_mode("Flashcard generation", prompt, max_output_tokens=1600),
            "Flashcard generation",
            key="flashcards",
        )

        cards = []
        for item in parsed[:max_cards]:
            cards.append(
                {
                    "front": str(item.get("front", "")).strip(),
                    "back": str(item.get("back", "")).strip(),
                    "focus_term": str(item.get("focus_term", "")).strip(),
                    "evidence": str(item.get("evidence", "")).strip(),
                }
            )

        return cards

    def answer_question(self, question: str, analysis: dict) -> dict:
        """
        Answer using only the uploaded document content, with explicit support signaling.
        """
        prompt = f"""
Task: Answer the user's study question using only the document.

Rules:
- If the document does not clearly support the answer, set "supported" to false.
- Keep the answer concise and grounded.
- Return 1 or 2 evidence sentences when possible.
- Return matched terms that connect the question to the notes.

Return JSON with this shape:
{{
  "supported": true,
  "answer": "string",
  "evidence": ["string"],
  "matched_terms": ["string"]
}}

User question:
{question}

Local topic hints:
{json.dumps(self._hint_topics(analysis), ensure_ascii=True)}

Document:
{self._document_excerpt(analysis)}
"""
        parsed = self._ensure_object(
            self._call_json_mode("Question answering", prompt, max_output_tokens=1200),
            "Question answering",
        )

        return {
            "supported": bool(parsed.get("supported", False)),
            "answer": str(parsed.get("answer", "")).strip(),
            "evidence": [str(item).strip() for item in parsed.get("evidence", []) if str(item).strip()][:2],
            "matched_terms": [str(item).strip() for item in parsed.get("matched_terms", []) if str(item).strip()][:6],
        }
