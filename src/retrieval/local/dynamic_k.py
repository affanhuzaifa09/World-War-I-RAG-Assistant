DEFAULT_K = 5
NARROW_K = 3
BROAD_K = 8

BROAD_SIGNALS = ("summarize", "summary", "explain", "overview", "list", "describe", "compare")
NARROW_SIGNALS = ("when", "who", "which year", "what year", "what date", "how many")


def determine_k(question: str) -> int:
    """
    Heuristic dynamic-k: adjust how many chunks to retrieve based on
    the shape of the question, not the LLM's judgment - cheap, fast,
    deterministic, and easy to unit test.

    Broad/summary questions get more chunks (more coverage needed).
    Narrow factual questions get fewer chunks (precision over recall,
    less irrelevant context for the LLM to sift through).
    """

    lowered = question.lower()

    if any(signal in lowered for signal in BROAD_SIGNALS):
        return BROAD_K

    if any(signal in lowered for signal in NARROW_SIGNALS):
        return NARROW_K

    return DEFAULT_K