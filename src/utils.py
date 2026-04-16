import re
from collections import Counter


STOP_WORDS = {
    "a",
    "about",
    "after",
    "all",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "during",
    "each",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "may",
    "might",
    "more",
    "most",
    "not",
    "of",
    "often",
    "on",
    "one",
    "only",
    "or",
    "other",
    "our",
    "out",
    "over",
    "same",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "under",
    "using",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


PUNCTUATION_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2022": "-",
    "\u2023": "-",
    "\u25aa": "-",
    "\u25cf": "-",
    "\u00a0": " ",
}


def normalize_text(text: str) -> str:
    """
    Normalize whitespace inside a single block of text.
    """
    return re.sub(r"\s+", " ", text).strip()


def normalize_inline_punctuation(text: str) -> str:
    """
    Replace common Unicode punctuation with simpler ASCII equivalents.
    """
    normalized = text
    for source, target in PUNCTUATION_REPLACEMENTS.items():
        normalized = normalized.replace(source, target)
    return normalized


def _normalized_repeat_key(line: str) -> str:
    """
    Build a loose repeat-detection key for likely headers and footers.
    """
    lowered = normalize_text(line).lower()
    lowered = re.sub(r"\d+", "<num>", lowered)
    lowered = re.sub(r"[^a-z<num>\s]", "", lowered)
    return normalize_text(lowered)


def _is_probably_noise_line(line: str) -> bool:
    """
    Filter obvious extraction noise such as page numbers and symbol-heavy fragments.
    """
    stripped = normalize_text(line)
    if not stripped:
        return True

    if re.fullmatch(r"(page\s+)?\d+(\s+of\s+\d+)?", stripped.lower()):
        return True

    letters = len(re.findall(r"[A-Za-z]", stripped))
    symbols = len(re.findall(r"[^A-Za-z0-9\s]", stripped))
    if letters == 0 and symbols > 0:
        return True

    if letters > 0 and symbols >= max(6, letters * 1.5):
        return True

    return False


def _is_heading_line(line: str) -> bool:
    """
    Detect short heading-like lines so they can become separate paragraph anchors.
    """
    stripped = normalize_text(line)
    if not stripped or len(stripped) > 80:
        return False

    if stripped.endswith((".", "?", "!")):
        return False

    words = stripped.split()
    if not words:
        return False

    capitalized_words = sum(1 for word in words if word[:1].isupper())
    return len(words) <= 8 and capitalized_words >= max(1, len(words) // 2)


def _is_bullet_line(line: str) -> bool:
    """
    Detect list-style lines that should stay as their own paragraphs.
    """
    stripped = line.lstrip()
    return bool(re.match(r"^(-|\*|\u2022|\d+\.)\s+", stripped))


def _merge_lines_into_paragraphs(lines: list[str]) -> list[str]:
    """
    Merge wrapped extraction lines back into readable paragraphs.
    """
    paragraphs = []
    current_parts = []

    def flush() -> None:
        if current_parts:
            paragraph = normalize_text(" ".join(current_parts))
            if paragraph:
                paragraphs.append(paragraph)
            current_parts.clear()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush()
            continue

        if _is_heading_line(line) or _is_bullet_line(line):
            flush()
            paragraphs.append(normalize_text(line))
            continue

        if not current_parts:
            current_parts.append(line)
            continue

        previous = current_parts[-1]
        should_join = (
            not previous.endswith((".", "?", "!", ":"))
            or line[:1].islower()
            or len(line.split()) <= 4
        )

        if should_join:
            current_parts.append(line)
        else:
            flush()
            current_parts.append(line)

    flush()
    return paragraphs


def clean_extracted_text(text: str) -> str:
    """
    Clean raw extracted text from PDF or TXT files before downstream study processing.
    """
    if not text:
        return ""

    cleaned = normalize_inline_punctuation(text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    raw_lines = [line.rstrip() for line in cleaned.split("\n")]
    repeat_counter = Counter(
        _normalized_repeat_key(line)
        for line in raw_lines
        if 4 <= len(normalize_text(line)) <= 80 and not _is_probably_noise_line(line)
    )
    repeated_keys = {key for key, count in repeat_counter.items() if count >= 3}

    filtered_lines = []
    for line in raw_lines:
        stripped = normalize_text(line)
        repeat_key = _normalized_repeat_key(stripped)

        if not stripped:
            filtered_lines.append("")
            continue

        if _is_probably_noise_line(stripped):
            filtered_lines.append("")
            continue

        if repeat_key in repeated_keys and (_is_heading_line(stripped) or len(stripped) < 55):
            continue

        filtered_lines.append(stripped)

    paragraphs = _merge_lines_into_paragraphs(filtered_lines)
    deduped_paragraphs = []

    for paragraph in paragraphs:
        if deduped_paragraphs and paragraph == deduped_paragraphs[-1]:
            continue
        deduped_paragraphs.append(paragraph)

    return "\n\n".join(deduped_paragraphs)


def split_paragraphs(text: str) -> list[str]:
    """
    Split cleaned text into logical paragraph blocks.
    """
    cleaned = clean_extracted_text(text)
    return [paragraph for paragraph in cleaned.split("\n\n") if paragraph.strip()]


def split_sentences(text: str) -> list[str]:
    """
    Split text into readable study sentences.
    """
    cleaned = normalize_text(text.replace("\n", " "))
    if not cleaned:
        return []

    raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [normalize_text(sentence) for sentence in raw_sentences if len(normalize_text(sentence)) >= 35]


def tokenize_words(text: str) -> list[str]:
    """
    Extract lowercase word tokens and filter out very short items.
    """
    return [word for word in re.findall(r"[A-Za-z][A-Za-z-]+", text.lower()) if len(word) > 2]


def count_words(text: str) -> int:
    """
    Count document words for the Streamlit metrics panel.
    """
    return len(tokenize_words(text))


def top_keywords(text: str, limit: int = 12) -> list[str]:
    """
    Return common non-stop-word keywords for lightweight local processing.
    """
    tokens = [token for token in tokenize_words(text) if token not in STOP_WORDS]
    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(limit)]


def dedupe_preserve_order(items: list[str]) -> list[str]:
    """
    Remove duplicates while keeping the original order.
    """
    seen = set()
    unique_items = []

    for item in items:
        key = item.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        unique_items.append(item)

    return unique_items


def natural_join(items: list[str]) -> str:
    """
    Join a short list of items into a natural-language phrase.
    """
    clean_items = [item for item in items if item]
    if not clean_items:
        return ""
    if len(clean_items) == 1:
        return clean_items[0]
    if len(clean_items) == 2:
        return f"{clean_items[0]} and {clean_items[1]}"
    return f"{', '.join(clean_items[:-1])}, and {clean_items[-1]}"


def shorten_text(text: str, max_chars: int = 160) -> str:
    """
    Shorten long study text without cutting it in a messy way.
    """
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned

    cutoff = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{cutoff}..."


def truncate_for_processing(
    text: str,
    max_chars: int = 45000,
    max_sentences: int = 450,
) -> tuple[str, bool]:
    """
    Keep long documents within safe local-processing limits.
    """
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return "", False

    kept_paragraphs = []
    total_chars = 0
    total_sentences = 0
    truncated = False

    for paragraph in paragraphs:
        paragraph_sentences = split_sentences(paragraph)
        paragraph_chars = len(paragraph) + 2

        if total_chars + paragraph_chars > max_chars or total_sentences + len(paragraph_sentences) > max_sentences:
            truncated = True
            break

        kept_paragraphs.append(paragraph)
        total_chars += paragraph_chars
        total_sentences += len(paragraph_sentences)

    if not kept_paragraphs and paragraphs:
        clipped = normalize_text(paragraphs[0])[:max_chars]
        return clipped, True

    return "\n\n".join(kept_paragraphs), truncated


def _chunk_sentences(sentences: list[str], max_chars: int) -> list[str]:
    """
    Break a very long paragraph into smaller sentence-based chunks.
    """
    if not sentences:
        return []

    chunks = []
    current_chunk = []

    for sentence in sentences:
        candidate = " ".join(current_chunk + [sentence]).strip()
        if current_chunk and len(candidate) > max_chars:
            chunks.append(" ".join(current_chunk).strip())
            current_chunk = [sentence]
        else:
            current_chunk.append(sentence)

    if current_chunk:
        chunks.append(" ".join(current_chunk).strip())

    return chunks


def chunk_text(text: str, max_chars: int = 1200) -> list[str]:
    """
    Split text into paragraph-aware chunks so the local app stays manageable.
    """
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return []

    prepared_paragraphs = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            prepared_paragraphs.append(paragraph)
            continue

        sentence_chunks = _chunk_sentences(split_sentences(paragraph), max_chars=max_chars)
        if sentence_chunks:
            prepared_paragraphs.extend(sentence_chunks)
        else:
            prepared_paragraphs.append(paragraph[:max_chars])

    chunks = []
    current_chunk = []
    current_length = 0

    for paragraph in prepared_paragraphs:
        paragraph_length = len(paragraph) + 2

        if current_chunk and current_length + paragraph_length > max_chars:
            chunks.append("\n\n".join(current_chunk).strip())
            current_chunk = [paragraph]
            current_length = paragraph_length
        else:
            current_chunk.append(paragraph)
            current_length += paragraph_length

    if current_chunk:
        chunks.append("\n\n".join(current_chunk).strip())

    return chunks
