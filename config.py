import os
from dotenv import load_dotenv



class MissingAPIKeyError(RuntimeError):
    """Raised at import time when no OpenAI key is configured."""


# Load environment variables from .env file
load_dotenv()

try:
    import streamlit as st

    api_key = st.secrets.get("OPENAI_API_KEY", None)
except Exception:
    api_key = None

# Priority 1: Streamlit secrets
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

# Priority 2: Environment variable (local)
elif os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Final fallback: stop with clear setup steps (app.py shows this to the owner).
else:
    raise MissingAPIKeyError(
        "OPENAI_API_KEY is not set. On Streamlit Cloud: app Settings > Secrets, "
        'add OPENAI_API_KEY = "sk-...". Locally: put OPENAI_API_KEY=sk-... in a .env '
        "file in the project root."
    )
