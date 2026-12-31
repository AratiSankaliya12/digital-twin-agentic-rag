"""
Turn exceptions into short messages that are safe to show visitors.

Before this, the app showed `Error: {str(e)}` in the chat. That leaks
internals (URLs, request ids, sometimes config hints) and reads like a
crash. Now visitors see a friendly line, and the full traceback goes to
the server log, where I can debug it.
"""
import traceback

import openai

GENERIC = "Sorry, something went wrong on my side while answering. Please try again in a moment."

MESSAGES = [
    (openai.APITimeoutError, "That took too long to answer. Please try again in a moment."),
    (openai.APIConnectionError, "I couldn't reach the AI service just now. Please try again in a moment."),
    (openai.RateLimitError, "I'm getting too many requests right now. Please try again in a minute."),
    (openai.AuthenticationError, "The app isn't configured correctly right now, so I can't answer. Please try again later."),
    (openai.BadRequestError, "I couldn't process that message. Try asking it a different way."),
]


def _chain(exc):
    """The exception and everything it wraps (raise ... from e / during handling)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def friendly_error(exc: BaseException) -> str:
    """Message for visitors. Never includes str(exc).
    Looks through wrapped exceptions too: setup_vectorstore re-raises an
    AuthenticationError as RuntimeError("Vector DB failed: ...")."""
    for e in _chain(exc):
        for exc_type, message in MESSAGES:
            if isinstance(e, exc_type):
                return message
    return GENERIC


def log_error(where: str, exc: BaseException) -> None:
    """Full details for the server log (Streamlit Cloud: 'Manage app' logs)."""
    print(f"\n❌ ERROR in {where}: {type(exc).__name__}: {exc}")
    traceback.print_exception(exc)
