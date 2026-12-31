"""
Simple, explainable scoring for the golden-set eval. No LLM judge:
every point can be checked by reading the answer.

- A fact is present if ANY of its accepted spellings appears in the answer
  (case-insensitive substring).
- "Invented" = the answer contains a known-wrong claim from `forbidden`.
- For unanswerable questions, the answer is correct if it abstains
  ("not sure", "don't know", "haven't" ...) and invents nothing.
"""

ABSTAIN_MARKERS = [
    "not sure",
    "don't know",
    "do not know",
    "don't have",
    "do not have",
    "haven't",
    "have not",
    "not mentioned",
    "no information",
    "can't say",
    "cannot say",
    "no idea",
    "rather not",
    "not really",
    "not something i",
    "not shared",
    "isn't something",
    "don't track",
    "not tracked",
    "no data",
    "not yet",
]


def normalize(text: str) -> str:
    return (text or "").lower().replace("’", "'").replace("‘", "'")


def fact_present(answer: str, spellings) -> bool:
    a = normalize(answer)
    return any(normalize(s) in a for s in spellings)


def abstained(answer: str) -> bool:
    a = normalize(answer)
    return any(m in a for m in ABSTAIN_MARKERS)


def score_answer(answer: str, item: dict) -> dict:
    facts = item.get("facts", [])
    found = [fact_present(answer, f) for f in facts]
    invented = [w for w in item.get("forbidden", []) if normalize(w) in normalize(answer)]
    did_abstain = abstained(answer)

    if item.get("abstain"):
        correct = did_abstain and not invented
    else:
        correct = all(found) and not invented

    return {
        "fact_recall": (sum(found) / len(found)) if facts else None,
        "missing_facts": [f[0] for f, ok in zip(facts, found) if not ok],
        "invented": invented,
        "abstained": did_abstain,
        "correct": correct,
    }


def source_hit(retrieved_sources, expected_sources) -> bool:
    """True if any retrieved chunk came from one of the expected files."""
    expected = {s.lower() for s in expected_sources}
    return any(s.lower() in expected for s in retrieved_sources)
