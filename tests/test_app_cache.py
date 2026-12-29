"""
Regression test for the "knowledge base rebuilt on every rerun" bug.

Streamlit re-runs app.py on every interaction. The vector store must be built
once and reused, and rebuilt only when assets/ changes. OpenAI is never
called: setup_vectorstore / create_agent_system are replaced with stubs that
count how often they run.
"""
import os

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import agent_module.agent as agent

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(REPO_ROOT, "02_The_Interface", "app.py")


@pytest.fixture
def stubbed_build(monkeypatch):
    calls = {"vectorstore": 0}
    fingerprint = {"value": "v1"}

    def fake_setup_vectorstore():
        calls["vectorstore"] += 1
        return object()

    monkeypatch.setattr(agent, "setup_vectorstore", fake_setup_vectorstore)
    monkeypatch.setattr(agent, "create_agent_system", lambda vs: object())
    monkeypatch.setattr(agent, "assets_fingerprint", lambda folder=None: fingerprint["value"])
    monkeypatch.chdir(REPO_ROOT)
    st.cache_resource.clear()
    yield calls, fingerprint
    st.cache_resource.clear()


def test_knowledge_base_built_once_across_reruns(stubbed_build):
    calls, _ = stubbed_build
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    for _ in range(4):  # simulate more interactions (each one is a full rerun)
        at.run()
    at.sidebar.checkbox[0].uncheck().run()  # a widget change is a rerun too
    assert not at.exception
    assert calls["vectorstore"] == 1


def test_knowledge_base_rebuilt_when_assets_change(stubbed_build):
    calls, fingerprint = stubbed_build
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.run()
    assert calls["vectorstore"] == 1

    fingerprint["value"] = "v2"  # e.g. resume.pdf was updated
    at.run()
    at.run()
    assert not at.exception
    assert calls["vectorstore"] == 2
