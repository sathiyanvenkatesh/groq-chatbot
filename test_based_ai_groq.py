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

# ---------- Setup ----------
st.set_page_config(page_title="AI Text Assistant", page_icon="✍️")

# override=True: edits to .env are picked up without restarting the app
load_dotenv(override=True)


@st.cache_resource
def get_client(api_key):
    # One cached client per API key
    return Groq(api_key=api_key, timeout=30.0, max_retries=2)


MAX_INPUT_CHARS = 5000

# Each task: input label, placeholder, button text, and the instructions for the AI
TASKS = {
    "1. Ask a Question": {
        "label": "Enter your question:",
        "placeholder": "e.g. What is the difference between a list and a tuple in Python?",
        "button": "Get Answer",
        "prompt": (
            "You are a helpful assistant. Answer the user's question accurately "
            "in simple language. Use examples where useful. If you are unsure, say so. "
            "Never invent information."
        ),
    },
    "2. Summarize Text": {
        "label": "Enter the text to summarize:",
        "placeholder": "Paste a paragraph or article here...",
        "button": "Summarize",
        "prompt": (
            "You are a summarization assistant. Summarize the user's text clearly "
            "and concisely. Start with a one-sentence summary, then list the key "
            "points as short bullet points. Do not add information that is not in the text."
        ),
    },
    "3. Generate Content": {
        "label": "Enter the topic:",
        "placeholder": "e.g. Benefits of learning Python",
        "button": "Generate",
        "prompt": (
            "You are a content writer. Write a short, well-structured, engaging "
            "piece about the user's topic: a title, an introduction, 3-4 main "
            "points with headings, and a brief conclusion. Keep it factual."
        ),
    },
    "4. Correct Grammar": {
        "label": "Enter the sentence or text:",
        "placeholder": "e.g. she dont like going to school on monday",
        "button": "Correct",
        "prompt": (
            "You are a grammar correction assistant. Correct the grammar, spelling "
            "and punctuation of the user's text while keeping its meaning. Reply in "
            "this format:\n\n**Corrected:** <corrected text>\n\n**Changes:** a short "
            "bullet list of what you fixed (or 'No changes needed')."
        ),
    },
}


def ask_groq(api_key, system_prompt, user_text, model, temperature):
    """Send one request to Groq. Returns (answer, stats) or (error_message, None)."""
    try:
        client = get_client(api_key)
        start_time = time.time()

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            temperature=temperature,
            max_tokens=1500,
        )

        elapsed = round(time.time() - start_time, 2)
        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            return "AI returned an empty response.", None

        stats = f"⏱ {elapsed} s · 🔢 {response.usage.total_tokens} tokens · 🤖 {model}"
        return answer, stats

    except AuthenticationError:
        return (
            f"Groq rejected the API key ending in …{api_key[-4:]}. It may have been "
            "deleted or mistyped. Create a new key at console.groq.com and paste it "
            "in the sidebar (or update GROQ_API_KEY in .env)."
        ), None
    except NotFoundError:
        return "Model not found. Check the model name.", None
    except RateLimitError:
        return "API rate limit exceeded. Try again later.", None
    except APITimeoutError:
        return "API request timed out.", None
    except APIConnectionError:
        return "Unable to connect. Check your internet.", None
    except APIStatusError as e:
        return f"Groq API error: {e.status_code}", None
    except Exception as e:
        return f"Unexpected error: {str(e)}", None


# ---------- Sidebar ----------
with st.sidebar:
    st.header("📋 Menu")
    task_name = st.radio("Choose a task:", list(TASKS.keys()))

    st.divider()
    st.header("⚙️ Settings")
    # Field starts empty so a pasted key never gets appended to a hidden old one.
    typed_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Paste a key from console.groq.com. Leave empty to use GROQ_API_KEY from .env.",
    ).strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    api_key = typed_key or env_key

    if typed_key:
        st.caption(f"Using key typed above (…{typed_key[-4:]})")
    elif env_key:
        st.caption(f"Using key from .env (…{env_key[-4:]})")
    else:
        st.info("Enter your Groq API key to get started.")

    model = st.selectbox(
        "Model",
        ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
        help="gpt-oss-20b is faster; gpt-oss-120b gives better answers.",
    )
    temperature = st.slider(
        "Creativity (temperature)",
        0.0, 1.0, 0.3, 0.1,
        help="Lower = more focused. Higher = more creative.",
    )

# ---------- Main page ----------
st.title("✍️ AI Text Assistant")
st.caption("Powered by Groq")

task = TASKS[task_name]
st.subheader(task_name)

user_text = st.text_area(
    task["label"],
    placeholder=task["placeholder"],
    height=200,
    key=f"input_{task_name}",  # each task keeps its own text
)
st.caption(f"{len(user_text)} / {MAX_INPUT_CHARS} characters")

if st.button(task["button"], type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not user_text.strip():
        st.warning("Please enter some text first.")
    elif len(user_text) > MAX_INPUT_CHARS:
        st.warning(
            f"Text is too long. Please keep it under {MAX_INPUT_CHARS} characters.")
    else:
        with st.spinner("Thinking..."):
            answer, stats = ask_groq(
                api_key, task["prompt"], user_text, model, temperature)

        if stats is None:
            st.error(answer)
        else:
            st.session_state[f"result_{task_name}"] = (answer, stats)

# Show the last result for this task (survives reruns)
result = st.session_state.get(f"result_{task_name}")
if result:
    answer, stats = result
    st.divider()
    st.markdown("### Result")
    st.markdown(answer)
    st.caption(stats)
