"""Error-handling tests (gap #7). No API calls."""
import os
import subprocess
import sys

import httpx
import openai
import pytest
import streamlit as st
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

import agent_module.agent as agent
import agent_module.voice_helper as voice_helper
from agent_module.errors import GENERIC, friendly_error

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(REPO_ROOT, "02_The_Interface", "app.py")
REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def api_error(cls, status):
    return cls("internal detail req_abc123", response=httpx.Response(status, request=REQ), body=None)


# --- friendly_error ---------------------------------------------------------

@pytest.mark.parametrize("exc, word", [
    (openai.APITimeoutError(request=REQ), "too long"),
    (openai.APIConnectionError(request=REQ), "couldn't reach"),
    (api_error(openai.RateLimitError, 429), "too many requests"),
    (api_error(openai.AuthenticationError, 401), "configured"),
])
def test_known_errors_get_specific_messages(exc, word):
    assert word in friendly_error(exc)


def test_wrapped_error_is_recognised():
    try:
        try:
            raise api_error(openai.AuthenticationError, 401)
        except Exception as inner:
            raise RuntimeError(f"Vector DB failed: {inner}") from inner
    except RuntimeError as outer:
        assert "configured" in friendly_error(outer)


def test_unknown_error_gets_generic_message_without_details():
    msg = friendly_error(RuntimeError("secret path /mount/src/app sk-123"))
    assert msg == GENERIC
    assert "sk-123" not in msg and "/mount" not in msg


# --- the app never shows raw exception text --------------------------------

@pytest.fixture
def failing_agent(monkeypatch):
    def boom(inputs):
        raise RuntimeError("internal detail sk-should-not-leak")

    monkeypatch.setattr(agent, "setup_vectorstore", lambda: object())
    monkeypatch.setattr(agent, "create_agent_system", lambda vs: RunnableLambda(boom))
    monkeypatch.setattr(agent, "assets_fingerprint", lambda folder=None: "test")
    monkeypatch.setattr(voice_helper, "generate_speech", lambda *a, **k: None)
    monkeypatch.chdir(REPO_ROOT)
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def test_app_shows_friendly_message_when_agent_fails(failing_agent):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    last = at.session_state["messages"][-1]["content"]
    assert last == GENERIC
    assert "sk-should-not-leak" not in last


# --- setup_vectorstore: the "no documents" check ---------------------------

class FakeChroma:
    @staticmethod
    def from_documents(documents, embedding, client):
        return {"n_chunks": len(documents)}


def test_documents_only_in_subfolder_are_loaded(tmp_path, monkeypatch):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "about.md").write_text("I am from Surat.")
    monkeypatch.setattr(agent, "DATA_FOLDER", str(tmp_path))
    monkeypatch.setattr(agent, "Chroma", FakeChroma)
    monkeypatch.setattr(agent, "OpenAIEmbeddings", lambda **kw: None)
    assert agent.setup_vectorstore()["n_chunks"] == 1  # used to raise ValueError


def test_empty_folder_still_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "DATA_FOLDER", str(tmp_path))
    with pytest.raises(ValueError):
        agent.setup_vectorstore()


# --- config: missing key gives clear setup steps ---------------------------

def test_missing_api_key_raises_clear_error():
    # An empty env var wins over .env (load_dotenv doesn't override), so this
    # simulates a deploy with no key configured.
    env = {**os.environ, "OPENAI_API_KEY": ""}
    result = subprocess.run(
        [sys.executable, "-c", "import config"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "MissingAPIKeyError" in result.stderr
    assert "Secrets" in result.stderr


def test_startup_failure_shows_friendly_message(monkeypatch):
    def broken_build():
        raise openai.AuthenticationError("bad key sk-xyz", response=httpx.Response(401, request=REQ), body=None)

    monkeypatch.setattr(agent, "setup_vectorstore", broken_build)
    monkeypatch.setattr(agent, "assets_fingerprint", lambda folder=None: "test-broken")
    monkeypatch.chdir(REPO_ROOT)
    st.cache_resource.clear()
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    st.cache_resource.clear()
    assert not at.exception  # no traceback page
    shown = " ".join(w.value for w in at.warning)
    assert "configured" in shown and "sk-xyz" not in shown
