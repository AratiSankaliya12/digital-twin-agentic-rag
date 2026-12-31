"""
Table-driven tests for classify_query (gaps #8 and #4). No API calls.

"retrieve" means substantive or casual_personal (the code searches assets/);
"skip" means small_talk or no_retrieval_needed.
"""
import pytest

from agent_module.agent import classify_query

RETRIEVE = {"substantive", "casual_personal"}
SKIP = {"small_talk", "no_retrieval_needed"}

CASES = [
    # --- greetings / small talk: skip ---
    ("hii", "small_talk"),
    ("Helloo!", "small_talk"),
    ("good morning", "small_talk"),
    ("thanks", "small_talk"),
    ("thanks a lot!", "small_talk"),            # was casual_personal (eval N2)
    ("thank you so much", "small_talk"),
    ("ok, thanks", "small_talk"),
    ("Are you an AI?", "small_talk"),           # was casual_personal (eval P1); answered by the system prompt
    ("are you a bot", "small_talk"),
    ("what's your name?", "small_talk"),

    # --- conversation meta: skip ---
    ("what was my last question?", "no_retrieval_needed"),
    ("what did I ask you earlier", "no_retrieval_needed"),

    # --- off-topic / general knowledge: skip ---
    ("what's the weather in Surat today?", "no_retrieval_needed"),
    ("what's the dollar rate today?", "no_retrieval_needed"),
    ("What is the capital of Japan?", "no_retrieval_needed"),  # was casual_personal (eval N3)
    ("Who is the prime minister of India?", "no_retrieval_needed"),
    ("How does photosynthesis work?", "no_retrieval_needed"),
    ("what's the tallest building in the world?", "no_retrieval_needed"),  # "build" used to match "building"
    ("What is the average storage size of a phone?", "no_retrieval_needed"),  # "rag" used to match "storage"/"average"

    # --- substantive personal questions: retrieve (k=8) ---
    ("Tell me about your bank project", "substantive"),
    ("What is the tech stack of your Digital Twin?", "substantive"),
    ("What is the tech stack of the Digital Twin project?", "substantive"),
    ("How do you prevent duplicate transfers?", "substantive"),
    ("What are your skills?", "substantive"),
    ("What challenges did you face?", "substantive"),
    ("Does my project match the role?", "substantive"),     # "match" used to make it off-topic
    ("Do your skills match this job?", "substantive"),
    ("What is RAG?", "substantive"),                         # answered in my own words from assets/
    ("Explain your agents", "substantive"),
    ("who are you", "substantive"),

    # --- short personal questions: light retrieval (k=3) ---
    ("Where are you from?", "casual_personal"),
    ("What's your nickname?", "casual_personal"),
    ("What's your CGPA?", "casual_personal"),
    ("Have you used AWS?", "casual_personal"),

    # --- vague follow-ups: keep retrieving (query gets enriched with the last question) ---
    ("tell me more", "casual_personal"),
    ("elaborate", "casual_personal"),
    ("how does it work?", "casual_personal"),   # "it" points back at the conversation
    ("what about that one?", "casual_personal"),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_classify_query(text, expected):
    assert classify_query(text) == expected


def test_curly_apostrophe_is_normalised():
    assert classify_query("what’s your name?") == "small_talk"


def test_case_and_whitespace_do_not_matter():
    assert classify_query("   TELL ME ABOUT YOUR PROJECTS  ") == "substantive"
