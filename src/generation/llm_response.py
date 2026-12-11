"""
LLM Response Generation
========================
Calls Groq API (llama-3.3-70b-versatile) to generate student support responses.

Provides two generation modes:
  - generate_emotion_aware_response()  — System B (emotion-guided)
  - generate_normal_response()         — System A (plain chatbot)

Both return a ResponseResult with the text, latency, and metadata.

Environment variable required:
  GROQ_API_KEY  — set in .env locally, or Streamlit secrets in production.
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

from groq import Groq
from dotenv import load_dotenv

from src.generation.prompt_builder import (
    build_emotion_aware_messages,
    build_normal_messages,
    summarise_history_for_context,
)

load_dotenv()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

GROQ_MODEL      = "llama-3.3-70b-versatile"
TEMPERATURE     = 0.7
TOP_P           = 0.9
MAX_TOKENS      = 1536    # enough for a thorough emotion-aware response (~300-350 words)


def _get_client() -> Groq:
    """Return a Groq client, reading the key from env or Streamlit secrets."""
    api_key = os.environ.get("GROQ_API_KEY", "")

    # Streamlit Cloud: secrets are injected into st.secrets and also into os.environ
    # by Streamlit itself, so the env lookup above covers both cases.
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            pass

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. "
            "Add it to .env locally or to Streamlit secrets in production."
        )
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ResponseResult:
    """
    Container for a generated response and its metadata.

    Fields
    ------
    text            : the generated response text
    system          : "emotion_aware" | "normal"
    emotion         : detected emotion (empty string for normal system)
    confidence      : classifier confidence (0.0 for normal system)
    low_confidence  : whether the classifier was uncertain
    latency_ms      : response generation time in milliseconds
    model           : model name used
    error           : error message if generation failed, else None
    prompt_tokens   : token count (if available)
    """
    text:           str
    system:         str
    emotion:        str            = ""
    confidence:     float          = 0.0
    low_confidence: bool           = False
    latency_ms:     float          = 0.0
    model:          str            = GROQ_MODEL
    error:          Optional[str]  = None
    prompt_tokens:  int            = 0

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.text.strip())


# ---------------------------------------------------------------------------
# Core call
# ---------------------------------------------------------------------------

def _call_groq(messages: list[dict]) -> tuple[str, float, int]:
    """
    Call Groq and return (response_text, latency_ms, prompt_tokens).
    Raises on failure — callers handle exceptions.
    """
    client = _get_client()
    start  = time.perf_counter()

    response = client.chat.completions.create(
        model       = GROQ_MODEL,
        messages    = messages,
        temperature = TEMPERATURE,
        top_p       = TOP_P,
        max_tokens  = MAX_TOKENS,
    )

    latency_ms    = (time.perf_counter() - start) * 1000
    text          = response.choices[0].message.content.strip()
    prompt_tokens = response.usage.prompt_tokens if response.usage else 0
    return text, latency_ms, prompt_tokens


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_emotion_aware_response(
    user_message:         str,
    conversation_history: list[dict],
    emotion:              str,
    confidence:           float,
    low_confidence:       bool,
) -> ResponseResult:
    """
    Generate an emotion-aware response using Groq (System B).

    Parameters
    ----------
    user_message          : current student message
    conversation_history  : list of previous {"role": ..., "content": ...}
    emotion               : predicted emotion label
    confidence            : classifier confidence score
    low_confidence        : True if confidence < threshold

    Returns
    -------
    ResponseResult
    """
    try:
        messages = build_emotion_aware_messages(
            user_message         = user_message,
            conversation_history = conversation_history,
            emotion              = emotion,
            confidence           = confidence,
            low_confidence       = low_confidence,
        )
        text, latency_ms, tokens = _call_groq(messages)
        log.info(f"[emotion_aware] emotion={emotion} conf={confidence:.2f} latency={latency_ms:.0f}ms tokens={tokens}")
        return ResponseResult(
            text           = text,
            system         = "emotion_aware",
            emotion        = emotion,
            confidence     = confidence,
            low_confidence = low_confidence,
            latency_ms     = latency_ms,
            model          = GROQ_MODEL,
            prompt_tokens  = tokens,
        )
    except Exception as exc:
        log.error(f"[emotion_aware] generation failed: {exc}")
        return ResponseResult(text="", system="emotion_aware", error=str(exc))


def generate_normal_response(
    user_message:         str,
    conversation_history: list[dict],
) -> ResponseResult:
    """
    Generate a standard (non-emotion-aware) response using Groq (System A).

    Parameters
    ----------
    user_message          : current student message
    conversation_history  : list of previous {"role": ..., "content": ...}

    Returns
    -------
    ResponseResult
    """
    try:
        messages = build_normal_messages(
            user_message         = user_message,
            conversation_history = conversation_history,
        )
        text, latency_ms, tokens = _call_groq(messages)
        log.info(f"[normal] latency={latency_ms:.0f}ms tokens={tokens}")
        return ResponseResult(
            text          = text,
            system        = "normal",
            latency_ms    = latency_ms,
            model         = GROQ_MODEL,
            prompt_tokens = tokens,
        )
    except Exception as exc:
        log.error(f"[normal] generation failed: {exc}")
        return ResponseResult(text="", system="normal", error=str(exc))


def generate_both_responses(
    user_message:           str,
    conversation_history_a: list[dict],
    conversation_history_b: list[dict],
    emotion:                str,
    confidence:             float,
    low_confidence:         bool,
) -> tuple[ResponseResult, ResponseResult]:
    """
    Generate responses from both System A (normal) and System B (emotion-aware).
    Returns (normal_result, emotion_aware_result).
    """
    normal_result = generate_normal_response(user_message, conversation_history_a)
    aware_result  = generate_emotion_aware_response(
        user_message, conversation_history_b, emotion, confidence, low_confidence
    )
    return normal_result, aware_result


# ---------------------------------------------------------------------------
# Health check  (replaces the old Ollama check — same function signature)
# ---------------------------------------------------------------------------

def check_ollama_available() -> tuple[bool, str]:
    """
    Check that GROQ_API_KEY is present and the Groq API is reachable.
    Keeps the same name so no other files need changing.
    """
    try:
        client = _get_client()
        # Lightweight call: list models to verify credentials
        client.models.list()
        return True, f"Groq API is available. Using model: {GROQ_MODEL}"
    except ValueError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"Groq API error: {exc}"


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    available, msg = check_ollama_available()
    print(f"Groq status: {msg}\n")
    if not available:
        exit(1)

    history = [
        {"role": "user",      "content": "I failed my mid-term and I feel terrible."},
        {"role": "assistant", "content": "I'm really sorry to hear that. Failing an exam is hard..."},
    ]
    message = "I don't even know if I should continue this course."

    print("--- Testing emotion-aware response (sadness) ---")
    result = generate_emotion_aware_response(
        user_message=message,
        conversation_history=history,
        emotion="sadness",
        confidence=0.78,
        low_confidence=False,
    )
    print(f"Success: {result.success}")
    print(f"Latency: {result.latency_ms:.0f}ms")
    print(f"Response:\n{result.text}\n")

    print("--- Testing normal response ---")
    result_n = generate_normal_response(message, history)
    print(f"Success: {result_n.success}")
    print(f"Latency: {result_n.latency_ms:.0f}ms")
    print(f"Response:\n{result_n.text}\n")
