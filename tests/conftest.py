import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

# config.py raises at import time without a key. Tests never call OpenAI,
# so a dummy value is enough.
os.environ.setdefault("OPENAI_API_KEY", "test-dummy-key")
