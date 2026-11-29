import os
import time

import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    NotFoundError,
    RateLimitError,
)

MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """
You are a helpful Python programming tutor.

Follow these instructions:
1. Give accurate answers.
2. Explain concepts in simple language.
3. Use examples wherever possible.
4. If you are unsure, say so.
5. Never invent information.
"""

st.set_page_config(page_title="Groq AI Chatbot", page_icon="🤖")

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    st.error("Groq API key is missing. Please check your .env file.")
    st.stop()


@st.cache_resource
def get_client():
    return Groq(api_key=API_KEY, timeout=30.0, max_retries=2)


client = get_client()


def ask_ai(history):
    """Send the chat history to Groq. Returns (answer, stats) or (error, None)."""
    try:
        start_time = time.time()

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
            temperature=0.3,
            max_tokens=1000,
        )

        elapsed = round(time.time() - start_time, 2)
        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            return "AI returned an empty response.", None

        stats = f"⏱ {elapsed} s · 🔢 {response.usage.total_tokens} tokens"
        return answer, stats

    except AuthenticationError:
        return "ERROR: Invalid Groq API key.", None
    except NotFoundError:
        return "ERROR: Model not found. Check the model name.", None
    except RateLimitError:
        return "ERROR: API rate limit exceeded. Try again later.", None
    except APITimeoutError:
        return "ERROR: API request timed out.", None
    except APIConnectionError:
        return "ERROR: Unable to connect. Check your internet.", None
    except APIStatusError as e:
        return f"Groq API error: {e.status_code}", None
    except Exception as e:
        return f"Unexpected error: {str(e)}", None


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    st.write(f"**Model:** `{MODEL}`")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- Main page ----------
st.title("🤖 Groq AI Chatbot")
st.caption("Your Python programming tutor")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("stats"):
            st.caption(msg["stats"])

question = st.chat_input("Ask a Python question...")

if question:
    if len(question) > 5000:
        st.warning("Question is too long. Please shorten it.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Only role/content go to the API
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, stats = ask_ai(history)

        if stats is None:
            st.error(answer)
        else:
            st.markdown(answer)
            st.caption(stats)

    if stats is None:
        # Don't keep failed turns in the history
        st.session_state.messages.pop()
    else:
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "stats": stats}
        )
