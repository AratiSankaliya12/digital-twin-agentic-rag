"""
Tests for per-visitor chat memory and history trimming.

Bug that was fixed: every visitor used session_id "streamlit_user_v2" and one
shared JSON file, so visitor B's answers were shaped by visitor A's chat, and
the whole (ever-growing) file was sent to the LLM every turn.
No OpenAI calls: the agent and vector store are fakes.
"""
import os

import pytest
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

import agent_module.agent as agent
import agent_module.voice_helper as voice_helper

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(REPO_ROOT, "02_The_Interface", "app.py")


def make_chat(n_pairs):
    msgs = []
    for i in range(n_pairs):
        msgs += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    return msgs


# --- trim_history -----------------------------------------------------------

def test_trim_keeps_last_n_messages():
    trimmed = agent.trim_history(make_chat(20), max_messages=10)
    assert len(trimmed) == 10
    assert trimmed[0].content == "q15"
    assert trimmed[-1].content == "a19"


def test_trim_short_history_unchanged():
    chat = make_chat(2)
    assert agent.trim_history(chat, max_messages=10) == chat


def test_trim_never_starts_with_an_answer():
    trimmed = agent.trim_history(make_chat(5), max_messages=3)
    assert trimmed[0].type == "human"
    assert [m.content for m in trimmed] == ["q4", "a4"]


def test_trim_empty_and_zero():
    assert agent.trim_history([], 10) == []
    assert agent.trim_history(None, 10) == []
    assert agent.trim_history(make_chat(3), 0) == []


# --- forced-retrieval wrapper ----------------------------------------------

class FakeVectorstore:
    def __init__(self):
        self.queries = []

    def as_retriever(self, search_kwargs=None):
        store = self

        class Retriever:
            def invoke(self, query):
                store.queries.append(query)
                return []

        return Retriever()


def run_wrapper(user_input, chat_history):
    seen = {}

    def fake_executor(inputs):
        seen["chat_history"] = inputs["chat_history"]
        return {"output": "ok", "intermediate_steps": []}

    vs = FakeVectorstore()
    wrapper = agent.make_forced_retrieval_runnable(RunnableLambda(fake_executor), vs)
    wrapper.invoke({"input": user_input, "chat_history": chat_history})
    return seen, vs


def test_llm_sees_only_trimmed_history():
    seen, _ = run_wrapper("hii", make_chat(30))  # small talk path
    assert len(seen["chat_history"]) == agent.MAX_HISTORY_MESSAGES

    seen, _ = run_wrapper("tell me about your bank project", make_chat(30))  # retrieval path
    assert len(seen["chat_history"]) == agent.MAX_HISTORY_MESSAGES


def test_followup_still_enriched_after_trimming():
    chat = make_chat(30) + [HumanMessage("tell me about your learning journey"), AIMessage("...")]
    _, vs = run_wrapper("tell me more", chat)
    assert vs.queries == ["tell me about your learning journey tell me more"]


# --- two visitors in the real app ------------------------------------------

@pytest.fixture
def fake_agent(monkeypatch):
    def fake_executor(inputs):
        # Reports how many past messages it was given, so the test can read it.
        return {"output": f"seen {len(inputs['chat_history'])}", "intermediate_steps": []}

    monkeypatch.setattr(agent, "setup_vectorstore", lambda: object())
    monkeypatch.setattr(agent, "create_agent_system", lambda vs: RunnableLambda(fake_executor))
    monkeypatch.setattr(agent, "assets_fingerprint", lambda folder=None: "test")
    monkeypatch.setattr(voice_helper, "generate_speech", lambda *a, **k: None)
    monkeypatch.chdir(REPO_ROOT)
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def send(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at.session_state["messages"][-1]["content"]


def test_two_visitors_have_separate_memory(fake_agent):
    visitor_a = AppTest.from_file(APP_PATH, default_timeout=30)
    visitor_b = AppTest.from_file(APP_PATH, default_timeout=30)
    visitor_a.run()
    visitor_b.run()

    assert send(visitor_a, "hello") == "seen 0"
    assert send(visitor_a, "how are you") == "seen 2"
    assert send(visitor_a, "what's up") == "seen 4"

    # Visitor B starts fresh: none of A's 6 messages leak in.
    assert send(visitor_b, "hi") == "seen 0"

    assert len(visitor_a.session_state["llm_history"].messages) == 6
    assert len(visitor_b.session_state["llm_history"].messages) == 2
    assert visitor_a.session_state["session_id"] != visitor_b.session_state["session_id"]


def test_no_shared_memory_file_written(fake_agent):
    def memory_files():
        return {
            f: os.path.getmtime(os.path.join(REPO_ROOT, f))
            for f in os.listdir(REPO_ROOT)
            if f.startswith("memory_agent_")
        }

    before = memory_files()
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    send(at, "hello")
    send(at, "again")
    assert memory_files() == before  # no shared file created or touched
