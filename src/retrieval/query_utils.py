import re
from typing import Set


QUESTION_STOPWORDS: Set[str] = {
    "a", "about", "an", "and", "are", "did", "do", "does", "for",
    "how", "in", "is", "main", "of", "on", "or", "the", "to",
    "was", "were", "what", "when", "where", "which", "who", "why",
}


def extract_keywords(question: str) -> str:
    """
    Strip question words and function words, leaving content words only.

    Some external search APIs (Gutendex's topic filter, Chronicling
    America's OCR search with ops=AND) match on individual keywords,
    not natural-language phrasing - a full question can return zero
    results even when its keywords would match fine. A heuristic, not
    true NLP - same trade-off spirit as the dynamic-k heuristic in
    Module 3.
    """

    words = re.findall(r"[A-Za-z]+", question)

    keywords = [word for word in words if word.lower() not in QUESTION_STOPWORDS]

    return " ".join(keywords) if keywords else question