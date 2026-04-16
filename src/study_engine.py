from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from collections import Counter

from src.utils import (
    STOP_WORDS,
    chunk_text,
    clean_extracted_text,
    dedupe_preserve_order,
    natural_join,
    normalize_text,
    shorten_text,
    split_sentences,
    tokenize_words,
    top_keywords,
)


RELATION_PATTERNS = [
    ("definition", ["is", "are", "refers to", "means", "is defined as", "can be defined as"]),
    ("composition", ["includes", "include", "contains", "consists of", "is made of", "has"]),
    (
        "process",
        ["involves", "requires", "works by", "occurs when", "happens when", "depends on", "uses", "builds", "produce", "produces"],
    ),
    (
        "effect",
        ["causes", "leads to", "results in", "affects", "improves", "reduces", "increases", "decreases", "absorb", "absorbs", "release", "releases", "help", "helps"],
    ),
    ("comparison", ["differs from", "is different from", "compared with", "unlike"]),
]


COMMON_VERBS = {
    "absorb",
    "absorbs",
    "affect",
    "affects",
    "build",
    "builds",
    "cause",
    "causes",
    "compare",
    "compares",
    "consist",
    "consists",
    "contain",
    "contains",
    "convert",
    "converts",
    "create",
    "creates",
    "decrease",
    "decreases",
    "depend",
    "depends",
    "describe",
    "describes",
    "happen",
    "happens",
    "help",
    "helps",
    "improve",
    "improves",
    "include",
    "includes",
    "increase",
    "increases",
    "involve",
    "involves",
    "lead",
    "leads",
    "mean",
    "means",
    "occur",
    "occurs",
    "produce",
    "produces",
    "reduce",
    "reduces",
    "refer",
    "refers",
    "release",
    "releases",
    "require",
    "requires",
    "result",
    "results",
    "start",
    "starts",
    "use",
    "uses",
    "work",
    "works",
}


GENERIC_STUDY_TERMS = {"concept", "document", "idea", "notes", "process", "system", "topic"}


def _normalize_phrase(phrase: str) -> str:
    """
    Normalize a possible topic phrase so similar variants collapse together.
    """
    lowered = normalize_text(phrase).lower()
    lowered = re.sub(r"^(the|a|an)\s+", "", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip(" -:;,")


def _format_label(phrase: str) -> str:
    """
    Turn a normalized topic phrase into a readable UI label.
    """
    return " ".join(word.capitalize() for word in phrase.split())


def _valid_topic_phrase(phrase: str) -> bool:
    """
    Filter out weak topic candidates before scoring them.
    """
    cleaned = _normalize_phrase(phrase)
    words = cleaned.split()

    if not cleaned or len(words) > 4:
        return False

    if any(word in STOP_WORDS for word in words if len(words) == 1):
        return False

    if len(words) == 1 and len(cleaned) < 5:
        return False

    if all(word in STOP_WORDS for word in words):
        return False

    if len(words) > 1 and any(word in STOP_WORDS or word in COMMON_VERBS for word in words):
        return False

    return True


def _extract_ngrams(tokens: list[str], n: int) -> list[str]:
    """
    Build simple local phrase candidates from consecutive non-stop-word tokens.
    """
    ngrams = []
    for index in range(len(tokens) - n + 1):
        gram = tokens[index : index + n]
        if gram[0] in STOP_WORDS or gram[-1] in STOP_WORDS:
            continue
        ngrams.append(" ".join(gram))
    return ngrams


def _strip_leading_filler(sentence: str) -> str:
    """
    Remove common lead-in words that do not help topic extraction.
    """
    return re.sub(
        r"^(in addition|for example|for instance|overall|in summary|however|therefore|thus|also)\s*,\s*",
        "",
        sentence,
        flags=re.IGNORECASE,
    )


def _extract_sentence_subject(sentence: str) -> str | None:
    """
    Pull out the likely sentence subject so facts can anchor to real concepts.
    """
    cleaned_sentence = _strip_leading_filler(sentence)
    subject_match = re.match(
        r"(?P<subject>(?:(?:the|a|an)\s+)?[A-Za-z][A-Za-z0-9\-\s]{2,60}?)\s+"
        r"(is|are|refers to|means|describes|includes|involves|requires|causes|affects|"
        r"uses|absorb|absorbs|release|releases|produce|produces|builds|converts|regulates|contains)\b",
        cleaned_sentence,
        flags=re.IGNORECASE,
    )

    if not subject_match:
        return None

    subject = _normalize_phrase(subject_match.group("subject"))
    if _valid_topic_phrase(subject):
        return subject

    return None


def _compress_detail(detail: str, max_chars: int = 140) -> str:
    """
    Shorten explanatory text so local study outputs are cleaner and easier to revise.
    """
    cleaned = normalize_text(detail)
    cleaned = re.sub(r"\[[^\]]+\]", "", cleaned)
    cleaned = re.sub(r"\([^)]+\)", "", cleaned)
    cleaned = re.split(
        r";|,\s+(?:which|that|because|while|although)\b|\s+(?:for example|for instance|such as)\s+",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = normalize_text(cleaned).strip(" ,;:-")
    return shorten_text(cleaned, max_chars=max_chars)


def _pick_anchor_terms(detail: str, max_terms: int = 3) -> list[str]:
    """
    Pull a few useful anchor terms from a detail string for takeaways.
    """
    anchors = []
    for token in tokenize_words(detail):
        if token in STOP_WORDS or token in COMMON_VERBS or token in GENERIC_STUDY_TERMS:
            continue
        if token.capitalize() in anchors:
            continue
        anchors.append(token.capitalize())
        if len(anchors) >= max_terms:
            break
    return anchors


class StudyEngine(ABC):
    """
    Abstract interface for local and future AI-powered study generation modes.
    """

    mode_name = "base"

    @abstractmethod
    def analyze_text(self, text: str) -> dict:
        pass

    @abstractmethod
    def generate_summary(self, analysis: dict, max_key_ideas: int = 4) -> dict:
        pass

    @abstractmethod
    def generate_quiz_questions(self, analysis: dict, num_questions: int = 5) -> dict:
        pass

    @abstractmethod
    def generate_flashcards(self, analysis: dict, max_cards: int = 6) -> list[dict]:
        pass

    @abstractmethod
    def answer_question(self, question: str, analysis: dict) -> dict:
        pass


class LocalStudyEngine(StudyEngine):
    """
    Stronger local heuristic engine that avoids external APIs while producing cleaner outputs.
    """

    mode_name = "local"

    def analyze_text(self, text: str) -> dict:
        cleaned_text = clean_extracted_text(text)
        chunks = chunk_text(cleaned_text, max_chars=1200)
        sentences = split_sentences(cleaned_text)
        topics = self._extract_topics(cleaned_text, sentences, chunks)
        facts = self._extract_facts(sentences, topics)

        return {
            "mode": self.mode_name,
            "text": cleaned_text,
            "sentences": sentences,
            "chunks": chunks,
            "topics": topics,
            "facts": facts,
        }

    def _extract_topics(self, text: str, sentences: list[str], chunks: list[str], limit: int = 8) -> list[dict]:
        """
        Extract smarter topic phrases by combining definition subjects, capitalized phrases,
        and frequent multi-word terms.
        """
        candidate_scores = Counter()

        for sentence in sentences:
            cleaned_sentence = _strip_leading_filler(sentence)

            subject = _extract_sentence_subject(cleaned_sentence)
            if subject:
                candidate_scores[subject] += 4.5

            article_phrase_match = re.findall(
                r"\b(?:the|a|an)\s+([A-Za-z][A-Za-z-]+(?:\s+[A-Za-z][A-Za-z-]+){0,2})\b",
                cleaned_sentence,
                flags=re.IGNORECASE,
            )
            for phrase in article_phrase_match:
                normalized = _normalize_phrase(phrase)
                if _valid_topic_phrase(normalized):
                    candidate_scores[normalized] += 1.2

            for capitalized in re.findall(r"\b[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2}\b", sentence):
                normalized = _normalize_phrase(capitalized)
                if _valid_topic_phrase(normalized):
                    candidate_scores[normalized] += 2.5

            tokens = [token for token in tokenize_words(sentence) if token not in STOP_WORDS]
            for n in (2, 3):
                for phrase in _extract_ngrams(tokens, n):
                    normalized = _normalize_phrase(phrase)
                    if _valid_topic_phrase(normalized):
                        candidate_scores[normalized] += 1

        for keyword in top_keywords(text, limit=14):
            normalized = _normalize_phrase(keyword)
            if _valid_topic_phrase(normalized):
                candidate_scores[normalized] += 0.4

        lowered_text = text.lower()
        lowered_chunks = [chunk.lower() for chunk in chunks]
        ranked_topics = []

        for phrase, base_score in candidate_scores.items():
            pattern = rf"\b{re.escape(phrase)}\b"
            occurrences = len(re.findall(pattern, lowered_text))
            if occurrences == 0:
                continue

            spread = sum(1 for chunk in lowered_chunks if re.search(pattern, chunk))
            multiword_bonus = 2.2 if len(phrase.split()) > 1 else -0.4
            score = base_score + (occurrences * 1.4) + (spread * 2.0) + multiword_bonus

            ranked_topics.append(
                {
                    "phrase": phrase,
                    "label": _format_label(phrase),
                    "score": score,
                }
            )

        ranked_topics.sort(key=lambda item: item["score"], reverse=True)

        selected_topics = []
        for topic in ranked_topics:
            if any(
                topic["phrase"] in existing["phrase"] or existing["phrase"] in topic["phrase"]
                for existing in selected_topics
            ):
                continue

            selected_topics.append(topic)
            if len(selected_topics) >= limit:
                break

        return selected_topics

    def _pick_topic_for_sentence(self, sentence: str, topics: list[dict]) -> dict | None:
        """
        Choose the best topic anchor for a sentence.
        """
        lowered = sentence.lower()
        sentence_subject = _extract_sentence_subject(sentence)

        if sentence_subject:
            for topic in topics:
                if topic["phrase"] == sentence_subject:
                    return topic

        matches = []

        for topic in topics:
            if re.search(rf"\b{re.escape(topic['phrase'])}\b", lowered):
                matches.append(topic)

        if not matches:
            return None

        matches.sort(key=lambda item: (len(item["phrase"].split()), item["score"]), reverse=True)
        return matches[0]

    def _build_fact(self, sentence: str, topic: dict, position: int) -> dict:
        """
        Convert a document sentence into a cleaner study fact.
        """
        concept_key = topic["phrase"]
        concept_label = topic["label"]
        relation = "general"
        detail = sentence
        verb_text = ""

        for relation_name, verbs in RELATION_PATTERNS:
            verbs_pattern = "|".join(re.escape(verb) for verb in sorted(verbs, key=len, reverse=True))
            match = re.search(
                rf"\b{re.escape(concept_key)}\b\s+(?P<verb>{verbs_pattern})\s+(?P<detail>.+)",
                sentence,
                flags=re.IGNORECASE,
            )
            if match:
                relation = relation_name
                verb_text = match.group("verb").lower()
                detail = match.group("detail")
                break

        compressed_detail = _compress_detail(detail)

        if relation == "definition":
            summary = f"{concept_label}: {compressed_detail}."
            question_prompt = f"Define {concept_label}."
        elif relation == "composition":
            summary = f"{concept_label} includes {compressed_detail}."
            question_prompt = f"What are the main parts or elements of {concept_label}?"
        elif relation == "process":
            summary = f"{concept_label} involves {compressed_detail}."
            question_prompt = f"How does {concept_label} work according to the notes?"
        elif relation == "effect":
            summary = f"{concept_label} {verb_text} {compressed_detail}."
            question_prompt = f"What effect does {concept_label} have according to the notes?"
        elif relation == "comparison":
            summary = f"{concept_label} is compared with {compressed_detail}."
            question_prompt = f"How is {concept_label} compared with other ideas in the notes?"
        else:
            compressed_sentence = _compress_detail(sentence, max_chars=150)
            if compressed_sentence.lower().startswith(concept_key):
                summary = f"{compressed_sentence.rstrip('.') }."
            else:
                summary = f"{concept_label}: {compressed_sentence}."
            question_prompt = f"What is important about {concept_label}?"

        summary = normalize_text(summary).replace("..", ".")
        evidence = shorten_text(normalize_text(sentence), max_chars=220)

        score = topic["score"] + (0.8 if relation != "general" else 0) + (0.5 if position < 3 else 0)
        return {
            "concept": concept_label,
            "concept_key": concept_key,
            "relation": relation,
            "summary": summary,
            "evidence": evidence,
            "question_prompt": question_prompt,
            "score": score,
            "anchors": _pick_anchor_terms(compressed_detail),
        }

    def _extract_facts(self, sentences: list[str], topics: list[dict], limit: int = 12) -> list[dict]:
        """
        Build reusable study facts from the strongest topic-anchored sentences.
        """
        facts = []
        seen_pairs = set()

        for position, sentence in enumerate(sentences):
            topic = self._pick_topic_for_sentence(sentence, topics)
            if not topic:
                continue

            fact = self._build_fact(sentence, topic, position)
            fact_key = (fact["concept"].lower(), fact["summary"].lower())
            if fact_key in seen_pairs:
                continue

            seen_pairs.add(fact_key)
            facts.append(fact)

        facts.sort(key=lambda item: item["score"], reverse=True)

        selected_facts = []
        seen_concepts = set()
        for fact in facts:
            concept_key = fact["concept"].lower()
            if concept_key in seen_concepts and len(selected_facts) >= limit // 2:
                continue
            selected_facts.append(fact)
            seen_concepts.add(concept_key)
            if len(selected_facts) >= limit:
                break

        return selected_facts

    def _build_takeaways(self, facts: list[dict], max_items: int = 4) -> list[str]:
        """
        Create more helpful and less repetitive revision takeaways.
        """
        takeaways = []
        used_concepts = set()

        for fact in facts:
            concept_key = fact["concept"].lower()
            if concept_key in used_concepts:
                continue

            anchors = natural_join(fact["anchors"][:3])

            if fact["relation"] == "definition":
                takeaway = f"Be ready to define {fact['concept']} clearly in your own words."
            elif fact["relation"] == "composition":
                takeaway = (
                    f"Memorize the main components of {fact['concept']}"
                    + (f", especially {anchors}." if anchors else ".")
                )
            elif fact["relation"] == "process":
                takeaway = f"Practice explaining the mechanism or steps involved in {fact['concept']}."
            elif fact["relation"] == "effect":
                if anchors:
                    takeaway = f"Know how {fact['concept']} changes or influences related ideas like {anchors}."
                else:
                    takeaway = f"Know the role that {fact['concept']} plays in the overall topic."
            elif fact["relation"] == "comparison":
                takeaway = f"Compare {fact['concept']} with nearby concepts so you can explain the difference."
            else:
                takeaway = f"Use {fact['concept']} as an anchor concept when reviewing this document."

            takeaways.append(takeaway)
            used_concepts.add(concept_key)

            if len(takeaways) >= max_items:
                break

        return dedupe_preserve_order(takeaways)

    def _unique_concept_facts(self, facts: list[dict], limit: int) -> list[dict]:
        """
        Prefer one strong fact per concept when building user-facing study outputs.
        """
        unique_facts = []
        seen_concepts = set()

        for fact in facts:
            concept_key = fact["concept"].lower()
            if concept_key in seen_concepts:
                continue
            unique_facts.append(fact)
            seen_concepts.add(concept_key)
            if len(unique_facts) >= limit:
                break

        return unique_facts

    def generate_summary(self, analysis: dict, max_key_ideas: int = 4) -> dict:
        """
        Generate a shorter and more study-friendly summary package.
        """
        facts = analysis.get("facts", [])
        topics = analysis.get("topics", [])
        sentences = analysis.get("sentences", [])

        if not sentences:
            return {
                "overview": "No summary could be generated from the uploaded text.",
                "key_topics": [],
                "key_ideas": [],
                "study_takeaways": [],
            }

        summary_facts = self._unique_concept_facts(facts, limit=max(4, max_key_ideas))
        key_topics = [topic["label"] for topic in topics[:6]]
        key_ideas = [fact["summary"] for fact in summary_facts[:max_key_ideas]]
        overview_parts = []

        if key_topics:
            overview_parts.append(f"Main focus: {natural_join(key_topics[:3])}.")

        if summary_facts:
            overview_parts.append(f"Core idea: {summary_facts[0]['summary']}")
        elif sentences:
            overview_parts.append(f"Core idea: {shorten_text(sentences[0], max_chars=150)}")

        if len(summary_facts) > 1:
            overview_parts.append(f"Also remember: {summary_facts[1]['summary']}")

        return {
            "overview": " ".join(overview_parts),
            "key_topics": key_topics,
            "key_ideas": key_ideas or [shorten_text(sentence, 150) for sentence in sentences[:max_key_ideas]],
            "study_takeaways": self._build_takeaways(summary_facts, max_items=4),
        }

    def generate_quiz_questions(self, analysis: dict, num_questions: int = 5) -> dict:
        """
        Build cleaner short-answer and multiple-choice questions from study facts.
        """
        facts = analysis.get("facts", [])
        if not facts:
            return {"short_answer": [], "multiple_choice": []}

        rng = random.Random(42)
        short_answer = []
        multiple_choice = []
        quiz_facts = self._unique_concept_facts(facts, limit=max(6, num_questions + 3))

        for fact in quiz_facts[:num_questions]:
            short_answer.append(
                {
                    "question": fact["question_prompt"],
                    "answer": fact["summary"],
                    "support": fact["evidence"],
                }
            )

        for index, fact in enumerate(quiz_facts):
            distractors = [
                candidate["summary"]
                for candidate in quiz_facts
                if candidate["concept"] != fact["concept"] and candidate["summary"] != fact["summary"]
            ]
            distractors = dedupe_preserve_order(distractors)[:3]

            if len(distractors) < 3:
                continue

            options = [fact["summary"], *distractors]
            rng.shuffle(options)
            multiple_choice.append(
                {
                    "question": f"Which statement best describes {fact['concept']}?",
                    "options": options,
                    "answer": fact["summary"],
                    "support": fact["evidence"],
                    "question_id": f"mcq-{index}",
                }
            )

            if len(multiple_choice) >= num_questions:
                break

        return {
            "short_answer": short_answer,
            "multiple_choice": multiple_choice,
        }

    def generate_flashcards(self, analysis: dict, max_cards: int = 6) -> list[dict]:
        """
        Generate revision-friendly flashcards with cleaner answers than raw sentence reuse.
        """
        cards = []
        for fact in self._unique_concept_facts(analysis.get("facts", []), limit=max_cards):
            cards.append(
                {
                    "front": fact["question_prompt"],
                    "back": fact["summary"],
                    "focus_term": fact["concept"],
                    "evidence": fact["evidence"],
                }
            )
        return cards

    def answer_question(self, question: str, analysis: dict) -> dict:
        """
        Answer questions using only document-backed content from the local analysis.
        """
        question_tokens = tokenize_words(question)
        if not question_tokens:
            return {
                "supported": False,
                "answer": "Please enter a more specific question.",
                "evidence": [],
                "matched_terms": [],
            }

        question_lower = question.lower()
        topic_hits = [
            topic["phrase"]
            for topic in analysis.get("topics", [])
            if re.search(rf"\b{re.escape(topic['phrase'])}\b", question_lower)
        ]

        ranked_chunks = []
        for chunk in analysis.get("chunks", []):
            chunk_tokens = set(tokenize_words(chunk))
            overlap = sorted(set(token for token in question_tokens if token in chunk_tokens))
            score = len(overlap) / max(1, len(set(question_tokens)))

            for topic_hit in topic_hits:
                if re.search(rf"\b{re.escape(topic_hit)}\b", chunk.lower()):
                    score += 0.25

            if score > 0:
                ranked_chunks.append((score, overlap, chunk))

        if not ranked_chunks:
            return {
                "supported": False,
                "answer": (
                    "The uploaded notes do not clearly support an answer to that question yet. "
                    "Try asking with terms that appear in the document."
                ),
                "evidence": [],
                "matched_terms": [],
            }

        ranked_chunks.sort(key=lambda item: item[0], reverse=True)
        best_score, matched_terms, best_chunk = ranked_chunks[0]
        evidence_sentences = []

        for sentence in split_sentences(best_chunk):
            sentence_tokens = set(tokenize_words(sentence))
            overlap = sorted(set(token for token in question_tokens if token in sentence_tokens))
            sentence_score = len(overlap) / max(1, len(set(question_tokens)))
            if sentence_score > 0:
                evidence_sentences.append((sentence_score, sentence))

        evidence_sentences.sort(key=lambda item: item[0], reverse=True)
        selected_evidence = [sentence for _, sentence in evidence_sentences[:2]]

        if best_score < 0.35 or len(matched_terms) < (1 if len(set(question_tokens)) <= 2 else 2):
            return {
                "supported": False,
                "answer": (
                    "I cannot answer that confidently using only the uploaded document. "
                    "The current notes do not contain enough direct support for a clear answer."
                ),
                "evidence": selected_evidence,
                "matched_terms": matched_terms,
            }

        return {
            "supported": True,
            "answer": " ".join(selected_evidence) if selected_evidence else shorten_text(best_chunk, 220),
            "evidence": selected_evidence,
            "matched_terms": matched_terms,
        }


def get_study_engine(mode: str = "local") -> StudyEngine:
    """
    Return the requested study engine. The local engine is the active implementation today.
    """
    if mode == "local":
        return LocalStudyEngine()

    if mode == "ai":
        from src.ai_engine import AIStudyEngine

        return AIStudyEngine()

    raise ValueError(
        f"Unsupported study engine mode: {mode}. "
        "Future API-backed modes can be added here without changing the app structure."
    )


def create_study_engine(
    preferred_mode: str = "local",
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """
    Resolve the requested study mode and fall back to local mode when AI mode is unavailable.
    """
    local_engine = LocalStudyEngine()

    if preferred_mode == "ai":
        try:
            from src.ai_engine import AIStudyEngine, ai_mode_is_configured
        except ImportError:
            return {
                "engine": local_engine,
                "local_engine": local_engine,
                "active_mode": "local",
                "requested_mode": "ai",
                "using_fallback": True,
                "message": (
                    "AI mode dependencies are not installed, so the app is using Local Mode."
                ),
            }

        if not ai_mode_is_configured(api_key):
            return {
                "engine": local_engine,
                "local_engine": local_engine,
                "active_mode": "local",
                "requested_mode": "ai",
                "using_fallback": True,
                "message": (
                    "AI-Powered Mode was selected, but no API key was provided. "
                    "The app is using Local Mode."
                ),
            }

        try:
            ai_engine = AIStudyEngine(api_key=api_key, model=model)
        except Exception as exc:
            return {
                "engine": local_engine,
                "local_engine": local_engine,
                "active_mode": "local",
                "requested_mode": "ai",
                "using_fallback": True,
                "message": (
                    "AI-Powered Mode could not be initialized, so the app is using Local Mode. "
                    f"Details: {exc}"
                ),
            }

        return {
            "engine": ai_engine,
            "local_engine": local_engine,
            "active_mode": "ai",
            "requested_mode": "ai",
            "using_fallback": False,
            "message": "AI-Powered Mode is active.",
        }

    return {
        "engine": local_engine,
        "local_engine": local_engine,
        "active_mode": "local",
        "requested_mode": "local",
        "using_fallback": False,
        "message": "Local Mode is active.",
    }
