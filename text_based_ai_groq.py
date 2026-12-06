import os
import time

import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIError,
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
    return Groq(api_key=api_key, timeout=60.0, max_retries=2)


MAX_INPUT_CHARS = 5000

MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

# Groq free tier caps some models' output tokens per minute; a request asking
# for more than this is rejected outright (429 "Request too large").
MODEL_MAX_TOKENS = {
    "qwen/qwen3.8-27b": 1000,
}


def cap_max_tokens(model, max_tokens):
    """Keep max_tokens within the model's per-request limit."""
    return min(max_tokens, MODEL_MAX_TOKENS.get(model, max_tokens))


def groq_error_message(e):
    """Groq's own explanation from an API error, if it sent one."""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        msg = body.get("error", {}).get("message") or body.get("message")
        if msg:
            return msg.split(" in organization")[0] + "."
    return ""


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

# Option 5 has its own screen (render_summarizer below)
SUMMARIZER_OPTION = "5. Paragraph Summarizer"

STYLE_INSTRUCTIONS = {
    "Concise Paragraph": "Write the summary as one cohesive paragraph.",
    "Bullet Points": "Format the summary as clear bullet points.",
    "One-Sentence TL;DR": "Write the summary in a single sentence.",
    "Key Takeaways": "List the most important takeaways clearly.",
}


# =====================================================================
# Options 1-4: simple one-shot tasks
# =====================================================================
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
            max_tokens=cap_max_tokens(model, 1500),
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
    except RateLimitError as e:
        return f"API rate limit exceeded. Try again later.\n\n{groq_error_message(e)}", None
    except APITimeoutError:
        return "API request timed out.", None
    except APIConnectionError:
        return "Unable to connect. Check your internet.", None
    except APIStatusError as e:
        return f"Groq API error: {e.status_code}", None
    except Exception as e:
        return f"Unexpected error: {str(e)}", None


def render_task(task_name, api_key, model, temperature):
    """Screen for options 1-4: text box, button, result."""
    task = TASKS[task_name]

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


# =====================================================================
# Option 5: Paragraph Summarizer (streaming + debug panel)
# =====================================================================
def render_summarizer(api_key, model, key_prefix="sum"):
    """Summarizer screen: input, controls, Generate/Debug buttons, result, debug panel."""
    if not api_key:
        st.info("👈 Enter your **Groq API Key** in the sidebar to begin.")
        return

    client = get_client(api_key)

    # Step 1: Take User Paragraph Input
    paragraph = st.text_area(
        "1. Paste the paragraph to summarize:",
        height=180,
        placeholder="Paste your paragraph or article text here...",
        key=f"{key_prefix}_paragraph",
    )

    if paragraph:
        st.caption(f"Input word count: **{len(paragraph.split())} words**")

    # Step 2: Generation Controls
    st.subheader("2. Adjust Generation Parameters")

    summary_style = st.selectbox(
        "Summary Style",
        options=list(STYLE_INSTRUCTIONS.keys()),
        index=0,
        key=f"{key_prefix}_style",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        beam_size = st.slider(
            "Beam Size",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
            help="Higher values make decoding more focused and deterministic (maps to lower temperature/top_p on Groq).",
            key=f"{key_prefix}_beam",
        )

    with col2:
        min_length = st.number_input(
            "Min Length (words)",
            min_value=10,
            max_value=500,
            value=30,
            step=5,
            key=f"{key_prefix}_min",
        )

    with col3:
        max_length = st.number_input(
            "Max Length (words)",
            min_value=20,
            max_value=1000,
            value=120,
            step=10,
            key=f"{key_prefix}_max",
        )

    # Validate min_length vs max_length
    if min_length >= max_length:
        st.error("⚠️ **Min Length** must be smaller than **Max Length**.")
        return

    btn_col1, btn_col2 = st.columns([3, 2])
    with btn_col1:
        summarize_btn = st.button(
            "✨ Generate Summary",
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_generate",
        )
    with btn_col2:
        debug_btn = st.button(
            "🐞 Debug Generation",
            use_container_width=True,
            help="Generate the summary and show the request, timings, token usage and model reasoning.",
            key=f"{key_prefix}_debug",
        )

    # Process & Stream Summary
    if not (summarize_btn or debug_btn):
        return

    debug_mode = debug_btn

    if not paragraph.strip():
        st.warning("Please enter a paragraph first.")
        return

    style_instruction = STYLE_INSTRUCTIONS.get(
        summary_style, "Provide a concise summary.")

    # Map beam_size (1..10) to Groq sampling parameters
    # Beam size 1 -> temperature 0.8 (exploratory); Beam size 10 -> temperature 0.0 (deterministic)
    mapped_temperature = round(max(0.0, 0.9 - (beam_size * 0.09)), 2)
    mapped_top_p = round(max(0.5, 1.0 - (beam_size * 0.04)), 2)

    # Convert max_length in words to approximate max_tokens (~1.4 tokens per word)
    max_tokens = int(max_length * 1.4)

    # gpt-oss models "think" before answering, and that thinking uses tokens too.
    # Keep reasoning short and add headroom so the summary isn't cut off.
    extra_args = {}
    if model.startswith("openai/gpt-oss"):
        extra_args["reasoning_effort"] = "low"
        max_tokens += 1024
    max_tokens = cap_max_tokens(model, max_tokens)

    system_prompt = (
        f"You are a precise text summarizer. {style_instruction} "
        f"Your summary MUST be between {min_length} and {max_length} words long. "
        "Include only facts from the provided text."
    )

    # Everything sent to Groq, kept in one dict so debug mode can show it as-is
    request_params = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": paragraph},
        ],
        "temperature": mapped_temperature,
        "top_p": mapped_top_p,
        "max_tokens": max_tokens,
        "stream": True,
        **extra_args,
    }

    # Filled in while streaming; shown in debug mode
    debug_info = {
        "chunks": 0,
        "first_token_s": None,
        "finish_reason": None,
        "usage": None,
        "response_id": None,
        "response_model": None,
        "reasoning": "",
    }

    st.subheader("📝 Generated Summary")
    try:
        start_time = time.perf_counter()
        stream = client.chat.completions.create(**request_params)

        def text_chunks():
            # Yield only the text pieces from Groq's streamed chunks,
            # recording debug details along the way
            for chunk in stream:
                debug_info["chunks"] += 1
                debug_info["response_id"] = debug_info["response_id"] or chunk.id
                debug_info["response_model"] = debug_info["response_model"] or chunk.model

                # Groq puts token usage on the last chunk
                x_groq = getattr(chunk, "x_groq", None)
                usage = getattr(x_groq, "usage", None) or getattr(chunk, "usage", None)
                if usage:
                    debug_info["usage"] = usage

                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    debug_info["finish_reason"] = choice.finish_reason

                # Reasoning models stream their "thinking" separately from the answer
                reasoning = getattr(choice.delta, "reasoning", None)
                if reasoning:
                    debug_info["reasoning"] += reasoning

                if choice.delta.content:
                    if debug_info["first_token_s"] is None:
                        debug_info["first_token_s"] = time.perf_counter() - start_time
                    yield choice.delta.content

        summary_output = st.write_stream(text_chunks()) or ""
        total_s = time.perf_counter() - start_time

        if not summary_output.strip():
            st.warning(
                "The model returned an empty summary. Try again or pick another model."
                + ("" if debug_mode else " Use 🐞 Debug Generation to see why."))
        else:
            # Display metrics
            orig_words = len(paragraph.split())
            sum_words = len(summary_output.split())
            st.caption(
                f"**Result:** {sum_words} words (Original: {orig_words} words) | "
                f"**Beam Size:** {beam_size} (`temp={mapped_temperature}`, `top_p={mapped_top_p}`)"
            )

        # ---------- Debug panel ----------
        if debug_mode:
            st.divider()
            st.subheader("🐞 Debug Info")

            usage = debug_info["usage"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total time", f"{total_s:.2f} s")
            m2.metric(
                "First token",
                f"{debug_info['first_token_s']:.2f} s" if debug_info["first_token_s"] else "—",
            )
            m3.metric("Prompt tokens", usage.prompt_tokens if usage else "—")
            m4.metric("Output tokens", usage.completion_tokens if usage else "—")

            finish = debug_info["finish_reason"]
            if finish == "length":
                st.warning(
                    f"⚠️ Stopped because it hit the **max_tokens** limit ({max_tokens}). "
                    "The summary may be cut off. Increase **Max Length**."
                )
            else:
                st.caption(f"Finish reason: `{finish}` (`stop` = finished normally)")

            if min_length <= len(summary_output.split()) <= max_length:
                st.caption(f"✅ Word count is within {min_length}–{max_length}.")
            else:
                st.caption(
                    f"⚠️ Word count {len(summary_output.split())} is outside the requested "
                    f"{min_length}–{max_length} range."
                )

            with st.expander("📤 Request sent to Groq", expanded=True):
                st.json(request_params)

            with st.expander("🧠 Model reasoning (thinking before answering)"):
                if debug_info["reasoning"].strip():
                    st.text(debug_info["reasoning"])
                else:
                    st.caption("This model did not return any reasoning text.")

            with st.expander("📥 Response details"):
                st.json({
                    "response_id": debug_info["response_id"],
                    "model": debug_info["response_model"],
                    "finish_reason": finish,
                    "stream_chunks": debug_info["chunks"],
                    "time_to_first_token_s": round(debug_info["first_token_s"] or 0, 3),
                    "total_time_s": round(total_s, 3),
                    "usage": usage.model_dump() if usage else None,
                })

            with st.expander("📝 Raw summary text"):
                st.code(summary_output or "(empty)", language="text")

    except AuthenticationError:
        st.error(
            f"Groq rejected the API key ending in …{api_key[-4:]}. Create a new key at "
            "console.groq.com and paste it in the sidebar (or update GROQ_API_KEY in .env)."
        )
    except NotFoundError:
        st.error(
            f"Model `{model}` was not found on Groq. Pick another model in the sidebar.")
    except RateLimitError as e:
        st.error(f"Groq rate limit reached. Wait a moment and try again.\n\n{groq_error_message(e)}")
    except APIConnectionError:
        st.error("Unable to connect to Groq. Check your internet connection.")
    except APIError as e:
        st.error(f"Groq API Error: {e.message}")
        if debug_mode:
            st.json({"status_code": getattr(e, "status_code", None), "body": e.body})
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
        if debug_mode:
            st.exception(e)


# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.header("📋 Menu")
    task_name = st.radio(
        "Choose a task:", list(TASKS.keys()) + [SUMMARIZER_OPTION])
    is_summarizer = task_name == SUMMARIZER_OPTION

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
        MODELS,
        help="gpt-oss-120b gives the best answers; gpt-oss-20b and qwen are faster.",
    )

    temperature = 0.3
    if not is_summarizer:
        # The summarizer has its own Beam Size control instead
        temperature = st.slider(
            "Creativity (temperature)",
            0.0, 1.0, 0.3, 0.1,
            help="Lower = more focused. Higher = more creative.",
        )

# =====================================================================
# Main page
# =====================================================================
st.title("✍️ AI Text Assistant")
st.caption("Powered by Groq")
st.subheader(task_name)

if is_summarizer:
    render_summarizer(api_key, model)
else:
    render_task(task_name, api_key, model, temperature)
