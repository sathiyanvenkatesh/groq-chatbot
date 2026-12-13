"""
AI Text Studio - a text-based AI application built with Streamlit + Groq.

Tools (top navigation bar):
    Home            - overview and quick links
    Ask AI          - chat with an AI assistant
    Summarize       - summarize any text in different styles
    Write           - generate paragraphs on any topic
    Q&A on text     - ask questions answered only from your own text
    Issue detector  - find bugs, errors and problems in code, error logs or text
    History         - every result is saved; search, re-read, download or delete

Run:
    python -m streamlit run text_based_AI_applciation.py

API key: paste it in the sidebar, or put GROQ_API_KEY=... in a .env file.
"""
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)

# =====================================================================
# Setup
# =====================================================================
st.set_page_config(
    page_title="AI Text Studio",
    page_icon=":material/auto_awesome:",
    layout="centered",
)

load_dotenv(override=True)

HERE = Path(__file__).resolve().parent
HISTORY_FILE = HERE / "conversation_history.json"

MAX_INPUT_CHARS = 20_000  # ~5,000 words; keeps requests inside model limits

MODELS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (best quality)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (faster)",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B (fastest)",
}
# Groq free tier rejects requests asking for more output tokens than this
MODEL_MAX_TOKENS = {"qwen/qwen3.8-27b": 1000}

UPLOAD_TYPES = ["txt", "md", "py", "java", "js", "ts", "html", "css", "json",
                "csv", "log", "xml", "yaml", "yml", "sql", "sh", "c", "cpp", "go"]

TOOL_ASK = "Ask AI"
TOOL_SUMMARIZE = "Summarize"
TOOL_WRITE = "Write"
TOOL_QA = "Q&A on text"
TOOL_ISSUES = "Issue detector"
TOOLS = [TOOL_ASK, TOOL_SUMMARIZE, TOOL_WRITE, TOOL_QA, TOOL_ISSUES]


# =====================================================================
# Conversation history (saved to a JSON file next to this script)
# =====================================================================
def load_history():
    """Read saved history. A damaged file is backed up instead of crashing the app."""
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        backup = HISTORY_FILE.with_suffix(f".broken-{int(time.time())}.json")
        try:
            HISTORY_FILE.replace(backup)
        except OSError:
            pass
        st.toast(f"History file was damaged and was backed up as {backup.name}.",
                 icon=":material/warning:")
        return []


def write_history_file(entries):
    """Write atomically (temp file + rename) so a crash never leaves half a file."""
    try:
        tmp = HISTORY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(HISTORY_FILE)
        return True
    except OSError as e:
        st.toast(f"Couldn't save history: {e}", icon=":material/error:")
        return False


def add_history(tool, user_input, output, **details):
    entry = {
        "id": uuid.uuid4().hex,
        "time": datetime.now().isoformat(timespec="seconds"),
        "tool": tool,
        "model": st.session_state.get("model"),
        "input": user_input,
        "output": output,
        "details": details,
    }
    st.session_state.history.append(entry)
    if st.session_state.get("save_history", True):
        write_history_file(st.session_state.history)


def delete_history(entry_id):
    st.session_state.history = [e for e in st.session_state.history if e["id"] != entry_id]
    write_history_file(st.session_state.history)


def clear_history():
    st.session_state.history = []
    write_history_file([])


def history_as_markdown(entries):
    lines = ["# AI Text Studio - conversation history\n"]
    for e in entries:
        lines += [
            f"## {e['tool']} - {e['time'].replace('T', ' ')}",
            f"*Model: {e.get('model') or 'n/a'}*\n",
            "**Input:**\n", e["input"], "",
            "**Output:**\n", e["output"], "\n---\n",
        ]
    return "\n".join(lines)


# =====================================================================
# Groq: client, streaming, friendly error handling
# =====================================================================
@st.cache_resource(max_entries=5)
def get_client(api_key):
    return Groq(api_key=api_key, timeout=60.0, max_retries=2)


def groq_message(e):
    """Groq's own explanation from an error response, without account details."""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        msg = (body.get("error") or {}).get("message") or body.get("message")
        if msg:
            return msg.split(" in organization")[0].rstrip(".") + "."
    return ""


def show_error(e):
    """Turn any exception into a clear, actionable message."""
    key = st.session_state.get("api_key", "")
    if isinstance(e, AuthenticationError):
        st.error(f"Groq rejected the API key ending in …{key[-4:]}. Create a new key at "
                 "console.groq.com and paste it in the sidebar.",
                 title="Invalid API key", icon=":material/key_off:")
    elif isinstance(e, RateLimitError):
        st.error(f"{groq_message(e)} Wait a minute and try again, or pick a different model "
                 "in the sidebar.", title="Rate limit reached", icon=":material/hourglass_top:")
    elif isinstance(e, NotFoundError):
        st.error("This model isn't available on Groq any more. Pick another model in the sidebar.",
                 title="Model not found", icon=":material/search_off:")
    elif isinstance(e, APITimeoutError):
        st.error("Groq took too long to answer. Try again, or shorten your input.",
                 title="Request timed out", icon=":material/timer_off:")
    elif isinstance(e, APIConnectionError):
        st.error("Couldn't reach Groq. Check your internet connection and try again.",
                 title="No connection", icon=":material/wifi_off:")
    elif isinstance(e, BadRequestError):
        st.error(f"{groq_message(e) or 'The request was rejected.'} If your text is very long, "
                 "try a shorter piece.", title="Request rejected", icon=":material/block:")
    elif isinstance(e, APIStatusError):
        st.error(f"Groq returned error {e.status_code}. This is usually temporary; try again shortly.",
                 title="Groq service problem", icon=":material/cloud_off:")
    else:
        st.error(f"{type(e).__name__}: {e}", title="Something went wrong",
                 icon=":material/error:")
        with st.expander("Technical details"):
            st.exception(e)


def request_args(max_tokens):
    model = st.session_state.model
    args = {"model": model, "temperature": st.session_state.temperature}
    if model.startswith("openai/gpt-oss"):
        # These models "think" before answering and that uses tokens too:
        # keep the thinking short and leave headroom for the answer.
        args["reasoning_effort"] = "low"
        max_tokens += 1024
    args["max_tokens"] = min(max_tokens, MODEL_MAX_TOKENS.get(model, max_tokens))
    return args


def stream_ai(messages, max_tokens, stats):
    """Yield the answer text piece by piece; fills `stats` with timing and token usage."""
    client = get_client(st.session_state.api_key)
    start = time.perf_counter()
    stream = client.chat.completions.create(messages=messages, stream=True,
                                            **request_args(max_tokens))
    for chunk in stream:
        x_groq = getattr(chunk, "x_groq", None)
        usage = getattr(x_groq, "usage", None) or getattr(chunk, "usage", None)
        if usage:
            stats["tokens"] = usage.total_tokens
        if chunk.choices:
            choice = chunk.choices[0]
            if choice.finish_reason:
                stats["finish_reason"] = choice.finish_reason
            if choice.delta.content:
                yield choice.delta.content
    stats["seconds"] = round(time.perf_counter() - start, 2)


def run_ai(messages, max_tokens=1500):
    """Stream an answer onto the page. Returns (text, stats), or (None, None) on failure."""
    stats = {}
    try:
        text = st.write_stream(stream_ai(messages, max_tokens, stats), cursor=":primary[▍]")
    except Exception as e:
        show_error(e)
        return None, None
    text = text if isinstance(text, str) else "".join(map(str, text or []))
    if not text.strip():
        st.warning("The AI returned an empty answer. Try again, or pick another model.",
                   icon=":material/help:")
        return None, None
    if stats.get("finish_reason") == "length":
        st.caption(":orange[:material/warning: The answer hit the length limit and may be cut off.]")
    return text, stats


def ask_ai_json(messages, max_tokens=2500):
    """Non-streaming call that must return a JSON object. Returns (dict, raw_text) or (None, None)."""
    try:
        client = get_client(st.session_state.api_key)
        response = client.chat.completions.create(
            messages=messages, response_format={"type": "json_object"},
            **request_args(max_tokens))
        raw = response.choices[0].message.content or ""
    except Exception as e:
        show_error(e)
        return None, None
    try:
        return json.loads(raw), raw
    except json.JSONDecodeError:
        return None, raw


def stats_caption(stats):
    if stats:
        parts = [f":material/timer: {stats.get('seconds', '?')} s"]
        if stats.get("tokens"):
            parts.append(f":material/token: {stats['tokens']} tokens")
        parts.append(f":material/smart_toy: {MODELS.get(st.session_state.model, st.session_state.model)}")
        st.caption(" · ".join(parts))


# =====================================================================
# Input helpers: typed or uploaded text, with validation
# =====================================================================
def read_upload(uploaded):
    """Decode an uploaded text file, trying the common encodings."""
    data = uploaded.getvalue()
    for encoding in ("utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return ""


def text_source(key, label, placeholder, height=200):
    """A 'Type or paste' / 'Upload a file' input. Returns the text (may be empty)."""
    source = st.segmented_control(
        "Input source", ["Type or paste", "Upload a file"],
        default="Type or paste", key=f"{key}_source", label_visibility="collapsed",
    ) or "Type or paste"

    if source == "Upload a file":
        uploaded = st.file_uploader(label, type=UPLOAD_TYPES, key=f"{key}_file",
                                    help="Text files only: .txt, .md, code files, logs, CSV, JSON…")
        text = read_upload(uploaded) if uploaded else ""
        if uploaded and not text.strip():
            st.warning("That file looks empty or isn't plain text.", icon=":material/description:")
        elif text:
            with st.expander(f"Preview: {uploaded.name}"):
                st.text(text[:3000] + ("\n…" if len(text) > 3000 else ""))
    else:
        text = st.text_area(label, placeholder=placeholder, height=height, key=f"{key}_text")

    if text:
        words = len(text.split())
        over = len(text) > MAX_INPUT_CHARS
        color = "red" if over else "gray"
        st.caption(f":{color}[{words:,} words · {len(text):,} / {MAX_INPUT_CHARS:,} characters]")
    return text


def validate(text, what="text", min_words=1):
    """Return an error message, or None when the input is fine."""
    if not text or not text.strip():
        return f"Please enter some {what} first."
    if len(text) > MAX_INPUT_CHARS:
        return (f"Your {what} is {len(text):,} characters. The limit is {MAX_INPUT_CHARS:,}; "
                "please shorten it or split it into parts.")
    if len(text.split()) < min_words:
        return f"Your {what} is very short. Please give at least {min_words} words."
    return None


def ready(text=None, what="text", min_words=1):
    """Check API key + input before calling the AI. Shows a message and returns False if not ready."""
    if not st.session_state.api_key:
        st.warning("Add your Groq API key in the sidebar to use the AI tools.",
                   icon=":material/key:")
        return False
    if text is not None:
        problem = validate(text, what, min_words)
        if problem:
            st.warning(problem, icon=":material/edit_note:")
            return False
    return True


def result_actions(text, filename, key):
    """Download button for a result."""
    st.download_button("Download", text, file_name=filename, mime="text/plain",
                       icon=":material/download:", key=f"{key}_download")


# =====================================================================
# Pages
# =====================================================================
def page_home():
    st.title(":material/auto_awesome: AI Text Studio")
    st.markdown("Your all-in-one AI writing and text assistant. Pick a tool to get started.")

    if not st.session_state.api_key:
        st.info("Paste your Groq API key in the sidebar (free at console.groq.com), "
                "or add `GROQ_API_KEY=...` to a `.env` file.",
                title="One step to get started", icon=":material/key:")

    cards = [
        (PAGES["ask"], "Chat with an AI assistant. Ask anything and follow up."),
        (PAGES["summarize"], "Turn long text into a short summary, bullet points or key takeaways."),
        (PAGES["write"], "Write paragraphs on any topic, in the tone and length you choose."),
        (PAGES["qa"], "Paste your own text and ask questions answered only from it."),
        (PAGES["issues"], "Find bugs in code, explain error messages, or spot problems in writing."),
        (PAGES["history"], "Everything you create is saved. Search, re-read and download it."),
    ]
    for row in range(0, len(cards), 2):
        cols = st.columns(2)
        for col, (page, text) in zip(cols, cards[row:row + 2]):
            with col.container(border=True, height="stretch"):
                st.page_link(page, icon=page.icon)
                st.caption(text)

    history = st.session_state.history
    if history:
        st.subheader("Your activity")
        cols = st.columns(3)
        cols[0].metric("Saved results", len(history), border=True)
        today = datetime.now().date().isoformat()
        cols[1].metric("Today", sum(e["time"].startswith(today) for e in history), border=True)
        top_tool = max(TOOLS, key=lambda t: sum(e["tool"] == t for e in history))
        cols[2].metric("Most used", top_tool, border=True)


def page_ask():
    st.title(":material/chat: Ask AI")

    messages = st.session_state.chat

    top = st.container(horizontal=True, vertical_alignment="center")
    top.caption("Ask anything. The AI remembers this conversation until you clear it.")
    if messages and top.button("New chat", icon=":material/add_comment:", type="tertiary"):
        st.session_state.chat = []
        st.rerun()

    persona = st.segmented_control(
        "Answer style", ["Helpful assistant", "Teacher", "Python expert", "Concise"],
        default="Helpful assistant", key="persona",
    ) or "Helpful assistant"
    system = {
        "Helpful assistant": "You are a friendly, accurate assistant. Use clear structure and "
                             "markdown. If you are unsure, say so. Never invent facts.",
        "Teacher": "You are a patient teacher. Explain step by step in simple language, "
                   "with a short example. Check understanding at the end.",
        "Python expert": "You are a senior Python developer. Give correct, idiomatic code "
                         "with brief explanations. Point out pitfalls.",
        "Concise": "Answer as briefly as possible while staying accurate. No filler.",
    }[persona]

    def use_suggestion():
        # Runs before the page redraws, so the pill can be reset safely here
        st.session_state.pending_prompt = st.session_state.chat_suggestion
        st.session_state.chat_suggestion = None

    if not messages:
        st.pills(
            "Try one of these", ["Explain machine learning simply",
                                 "Write a Python function to reverse a string",
                                 "Tips for writing a good email",
                                 "What is the difference between a list and a tuple?"],
            key="chat_suggestion", on_change=use_suggestion,
        )
    suggestion = st.session_state.pop("pending_prompt", None)

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("stats"):
                stats_caption(msg["stats"])

    prompt = st.chat_input("Type your question…", submit_mode="disable",
                           max_chars=MAX_INPUT_CHARS)
    if suggestion and not prompt:
        prompt = suggestion

    if prompt:
        if not ready():
            return
        with st.chat_message("user"):
            st.markdown(prompt)
        history = [{"role": m["role"], "content": m["content"]} for m in messages[-20:]]
        with st.chat_message("assistant"):
            answer, stats = run_ai([{"role": "system", "content": system}, *history,
                                    {"role": "user", "content": prompt}])
            stats_caption(stats)
        if answer:
            messages.append({"role": "user", "content": prompt})
            messages.append({"role": "assistant", "content": answer, "stats": stats})
            add_history(TOOL_ASK, prompt, answer, style=persona)
            st.rerun()


def page_summarize():
    st.title(":material/summarize: Summarize")
    st.caption("Paste or upload any text and get a clear summary.")

    text = text_source("sum", "Text to summarize", "Paste an article, report, email or notes…")

    c1, c2 = st.columns(2)
    style = c1.selectbox("Style", ["Short paragraph", "Bullet points", "Key takeaways",
                                   "Simple English", "Executive summary", "One sentence (TL;DR)"])
    length = c2.segmented_control("Length", ["Short", "Medium", "Long"], default="Medium") or "Medium"
    target = {"Short": 60, "Medium": 120, "Long": 250}[length]

    if st.button("Summarize", type="primary", icon=":material/auto_awesome:", width="stretch"):
        if ready(text, "text", min_words=15):
            # A summary should always be shorter than the original: cap at half its length
            target = min(target, max(15, len(text.split()) // 2))
            prompt = (f"Summarize the text below.\nStyle: {style}.\nTarget length: about {target} "
                      "words (ignore this for one-sentence style).\nRules: keep the original meaning, "
                      "use only facts from the text, do not add opinions.\n\nTEXT:\n" + text)
            with st.container(border=True):
                summary, stats = run_ai([
                    {"role": "system", "content": "You are an expert summarizer."},
                    {"role": "user", "content": prompt}], max_tokens=target * 3)
            if summary:
                st.session_state.sum_result = (summary, stats, len(text.split()))
                add_history(TOOL_SUMMARIZE, text, summary, style=style, length=length)
                st.rerun()

    if result := st.session_state.get("sum_result"):
        summary, stats, original_words = result
        st.subheader("Summary")
        with st.container(border=True):
            st.markdown(summary)
        summary_words = len(summary.split())
        cols = st.columns(3)
        cols[0].metric("Original", f"{original_words:,} words")
        cols[1].metric("Summary", f"{summary_words:,} words")
        cols[2].metric("Shorter by", f"{max(0, 1 - summary_words / max(original_words, 1)):.0%}")
        stats_caption(stats)
        result_actions(summary, "summary.txt", "sum")


def page_write():
    st.title(":material/edit_note: Write")
    st.caption("Describe what you need and the AI writes it for you.")

    topic = st.text_area("What should it be about?", height=100, key="write_topic",
                         placeholder="e.g. Why learning Python is useful for data science")
    c1, c2, c3 = st.columns(3)
    tone = c1.selectbox("Tone", ["Professional", "Friendly", "Academic", "Persuasive",
                                 "Simple", "Creative"])
    audience = c2.selectbox("Audience", ["General", "Students", "Beginners", "Experts",
                                         "Business", "Children"])
    paragraphs = c3.number_input("Paragraphs", 1, 6, 1)
    length = st.segmented_control("Length per paragraph", ["Short", "Medium", "Long"],
                                  default="Medium") or "Medium"
    words = {"Short": 60, "Medium": 120, "Long": 200}[length]
    extra = st.text_input("Anything else? (optional)",
                          placeholder="e.g. include an example, mention three benefits, end with a question")

    if st.button("Write it", type="primary", icon=":material/auto_awesome:", width="stretch"):
        if ready(topic, "topic", min_words=2):
            prompt = (f"Write {paragraphs} paragraph(s) about: {topic}\n"
                      f"Tone: {tone}. Audience: {audience}. About {words} words per paragraph.\n"
                      + (f"Extra instructions: {extra}\n" if extra.strip() else "")
                      + "Write well-structured, accurate prose. Do not add a title unless asked.")
            with st.container(border=True):
                text, stats = run_ai([
                    {"role": "system", "content": "You are a skilled writer."},
                    {"role": "user", "content": prompt}], max_tokens=words * paragraphs * 2)
            if text:
                st.session_state.write_result = (text, stats)
                add_history(TOOL_WRITE, topic, text, tone=tone, audience=audience,
                            paragraphs=paragraphs, length=length)
                st.rerun()

    if result := st.session_state.get("write_result"):
        text, stats = result
        st.subheader("Your text")
        with st.container(border=True):
            st.markdown(text)
        st.caption(f"{len(text.split()):,} words")
        stats_caption(stats)
        result_actions(text, "paragraph.txt", "write")


def page_qa():
    st.title(":material/quiz: Q&A on your text")
    st.caption("Give the AI a document, then ask questions. Answers come only from your text.")

    with st.container(border=True):
        st.markdown("**1. Your text**")
        context = text_source("qa", "Document", "Paste a document, article, notes, policy…",
                              height=180)

    # Start a fresh conversation when the document changes
    context_id = hash(context)
    if st.session_state.get("qa_context_id") != context_id:
        st.session_state.qa_context_id = context_id
        st.session_state.qa_chat = []

    st.markdown("**2. Ask questions**")
    for msg in st.session_state.qa_chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about your text…", submit_mode="disable",
                             max_chars=2000)
    if question:
        if not ready(context, "document", min_words=5):
            return
        with st.chat_message("user"):
            st.markdown(question)
        system = ("Answer the user's questions using ONLY the document below. "
                  "If the answer is not in the document, say clearly: "
                  "\"I couldn't find that in your text.\" Do not use outside knowledge. "
                  "Where helpful, quote the relevant sentence in italics.\n\nDOCUMENT:\n" + context)
        past = [{"role": m["role"], "content": m["content"]} for m in st.session_state.qa_chat[-10:]]
        with st.chat_message("assistant"):
            answer, stats = run_ai([{"role": "system", "content": system}, *past,
                                    {"role": "user", "content": question}])
            stats_caption(stats)
        if answer:
            st.session_state.qa_chat += [{"role": "user", "content": question},
                                         {"role": "assistant", "content": answer}]
            add_history(TOOL_QA, f"Q: {question}\n\nDocument (start): {context[:300]}…", answer)
            st.rerun()


SEVERITY_BADGE = {
    "critical": (":material/error:", "red", "Critical"),
    "major": (":material/warning:", "orange", "Major"),
    "minor": (":material/info:", "blue", "Minor"),
    "suggestion": (":material/lightbulb:", "green", "Suggestion"),
}


def page_issues():
    st.title(":material/bug_report: Issue detector")
    st.caption("Find bugs in code, understand error messages, or check writing for problems.")

    kind = st.segmented_control(
        "What are you checking?", ["Code", "Error message", "Text / writing"],
        default="Code", key="issue_kind") or "Code"

    hints = {
        "Code": ("Paste your code", "def average(nums):\n    return sum(nums) / len(nums)"),
        "Error message": ("Paste the error or stack trace",
                          "Traceback (most recent call last):\n  File \"app.py\", line 4, in <module>\n"
                          "ModuleNotFoundError: No module named 'dotenv'"),
        "Text / writing": ("Paste your text", "Their going to the meeting tomorow, which start at 10."),
    }
    label, placeholder = hints[kind]
    language = None
    if kind == "Code":
        language = st.selectbox("Language", ["Auto-detect", "Python", "Java", "JavaScript",
                                             "TypeScript", "SQL", "C/C++", "Go", "HTML/CSS", "Other"])
    text = text_source("issue", label, placeholder, height=220)

    if st.button("Find issues", type="primary", icon=":material/search:", width="stretch"):
        if ready(text, label.lower().replace("paste ", ""), min_words=1):
            focus = {
                "Code": "bugs, crashes, edge cases (empty input, None, division by zero), security "
                        "problems, performance, and readability. Language: " + (language or "auto-detect"),
                "Error message": "what the error means, the most likely root causes, and exact steps "
                                 "to fix it",
                "Text / writing": "spelling, grammar, punctuation, unclear sentences, tone and "
                                  "factual or logical problems",
            }[kind]
            schema = ('{"summary": "one or two sentence overview", '
                      '"issues": [{"severity": "critical|major|minor|suggestion", '
                      '"title": "short name", "location": "line number, word or section, or empty", '
                      '"explanation": "what is wrong and why", "fix": "the corrected code or text, '
                      'or exact steps"}], '
                      '"corrected": "the full corrected version (code or text), or empty for '
                      'error messages"}')
            messages = [
                {"role": "system", "content": "You are an expert reviewer. Reply with a single "
                                              "JSON object only, exactly in this shape: " + schema},
                {"role": "user", "content": f"Check this {kind.lower()} for {focus}.\n"
                                            "Only report real issues; an empty list is fine.\n\n" + text},
            ]
            with st.spinner("Checking for issues…"):
                report, raw = ask_ai_json(messages)
            if report is None and raw:
                st.warning("The AI's reply wasn't in the expected format, so here it is as plain text.",
                           icon=":material/data_object:")
                st.markdown(raw)
            elif report is not None:
                st.session_state.issue_result = (report, kind, language)
                add_history(TOOL_ISSUES, text, json.dumps(report, indent=2, ensure_ascii=False),
                            kind=kind)
                st.rerun()

    if result := st.session_state.get("issue_result"):
        report, checked_kind, checked_language = result
        # Syntax highlighting language for code fixes (None = plain)
        code_lang = {"Python": "python", "Java": "java", "JavaScript": "javascript",
                     "TypeScript": "typescript", "SQL": "sql", "C/C++": "cpp", "Go": "go",
                     "HTML/CSS": "html"}.get(checked_language)
        issues = [i for i in report.get("issues", []) if isinstance(i, dict)]

        st.subheader("Report")
        if report.get("summary"):
            st.markdown(report["summary"])

        counts = {s: sum(str(i.get("severity", "")).lower() == s for i in issues) for s in SEVERITY_BADGE}
        cols = st.columns(4)
        for col, (sev, (icon, color, name)) in zip(cols, SEVERITY_BADGE.items()):
            col.metric(name, counts[sev], border=True)

        if not issues:
            st.success("No issues found. Looks good!", icon=":material/check_circle:")

        order = list(SEVERITY_BADGE)
        issues.sort(key=lambda i: order.index(str(i.get("severity", "")).lower())
                    if str(i.get("severity", "")).lower() in order else len(order))
        for n, issue in enumerate(issues, 1):
            sev = str(issue.get("severity", "")).lower()
            icon, color, name = SEVERITY_BADGE.get(sev, (":material/help:", "gray", "Note"))
            with st.container(border=True):
                head = st.container(horizontal=True, vertical_alignment="center")
                head.badge(name, icon=icon, color=color)
                head.markdown(f"**{issue.get('title') or f'Issue {n}'}**")
                if issue.get("location"):
                    head.caption(f":material/location_on: {issue['location']}")
                if issue.get("explanation"):
                    st.markdown(issue["explanation"])
                if issue.get("fix"):
                    st.markdown("**How to fix**")
                    if checked_kind == "Code":
                        st.code(issue["fix"], language=code_lang)
                    else:
                        st.markdown(issue["fix"])

        if report.get("corrected"):
            with st.expander("Corrected version", icon=":material/check:"):
                if checked_kind == "Code":
                    st.code(report["corrected"], language=code_lang)
                else:
                    st.markdown(report["corrected"])
            result_actions(report["corrected"], "corrected.txt", "issue")


def page_history():
    st.title(":material/history: History")
    history = st.session_state.history

    if not history:
        st.info("Nothing saved yet. Results from every tool appear here automatically.",
                icon=":material/inbox:")
        return

    st.caption(f"{len(history)} saved results · stored in `{HISTORY_FILE.name}` next to the app")

    actions = st.container(horizontal=True)
    actions.download_button("Download as Markdown", history_as_markdown(history),
                            file_name="ai_history.md", mime="text/markdown",
                            icon=":material/description:")
    actions.download_button("Download as JSON", json.dumps(history, indent=2, ensure_ascii=False),
                            file_name="ai_history.json", mime="application/json",
                            icon=":material/data_object:")
    with actions.popover("Clear all", icon=":material/delete_sweep:"):
        st.markdown("Delete **all** saved history? This can't be undone.")
        if st.button("Yes, delete everything", type="primary", icon=":material/delete_forever:"):
            clear_history()
            st.rerun()

    c1, c2 = st.columns([1, 1], vertical_alignment="bottom")
    tools = c1.pills("Filter by tool", TOOLS, selection_mode="multi", key="history_tools")
    search = c2.text_input("Search", placeholder="Search inputs and outputs…",
                           key="history_search", icon=":material/search:")

    shown = [e for e in reversed(history)
             if (not tools or e["tool"] in tools)
             and (not search or search.lower() in (e["input"] + e["output"]).lower())]
    if not shown:
        st.caption("No results match your filters.")
        return

    icons = {TOOL_ASK: ":material/chat:", TOOL_SUMMARIZE: ":material/summarize:",
             TOOL_WRITE: ":material/edit_note:", TOOL_QA: ":material/quiz:",
             TOOL_ISSUES: ":material/bug_report:"}
    for e in shown[:100]:
        when = e["time"].replace("T", " ")[:16]
        preview = " ".join(e["input"].split())[:70]
        with st.expander(f"{e['tool']} · {when} · {preview}", icon=icons.get(e["tool"])):
            st.markdown("**Input**")
            st.text(e["input"][:4000] + ("\n…" if len(e["input"]) > 4000 else ""))
            st.markdown("**Output**")
            if e["tool"] == TOOL_ISSUES:
                st.code(e["output"], language="json")
            else:
                st.markdown(e["output"])
            meta = st.container(horizontal=True, vertical_alignment="center")
            meta.caption(f"Model: {e.get('model') or 'n/a'}")
            if meta.button("Delete", key=f"del_{e['id']}", icon=":material/delete:", type="tertiary"):
                delete_history(e["id"])
                st.rerun()
    if len(shown) > 100:
        st.caption(f"Showing the newest 100 of {len(shown)}. Use search to narrow down.")


# =====================================================================
# Session state (initialized in one place)
# =====================================================================
defaults = {"chat": [], "qa_chat": [], "history": None}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v
if st.session_state.history is None:
    st.session_state.history = load_history()


# =====================================================================
# Sidebar: settings
# =====================================================================
with st.sidebar:
    st.header(":material/tune: Settings")

    typed_key = st.text_input("Groq API key", type="password", placeholder="gsk_…",
                              help="Get a free key at console.groq.com. Leave empty to use "
                                   "GROQ_API_KEY from your .env file.").strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    st.session_state.api_key = typed_key or env_key
    if typed_key:
        st.caption(f":green[:material/check_circle:] Using the key typed above (…{typed_key[-4:]})")
    elif env_key:
        st.caption(f":green[:material/check_circle:] Using the key from .env (…{env_key[-4:]})")
    else:
        st.caption(":orange[:material/warning:] No API key yet")

    st.session_state.model = st.selectbox("Model", list(MODELS), format_func=MODELS.get)
    st.session_state.temperature = st.slider(
        "Creativity", 0.0, 1.0, 0.4, 0.1,
        help="Lower = focused and consistent. Higher = more varied and creative.")

    st.session_state.save_history = st.toggle(
        "Save history to disk", value=True,
        help=f"Saves every result to {HISTORY_FILE.name} so it's still there next time.")


# =====================================================================
# Top navigation
# =====================================================================
PAGES = {
    "home": st.Page(page_home, title="Home", icon=":material/home:", url_path="home", default=True),
    "ask": st.Page(page_ask, title="Ask AI", icon=":material/chat:", url_path="ask"),
    "summarize": st.Page(page_summarize, title="Summarize", icon=":material/summarize:",
                         url_path="summarize"),
    "write": st.Page(page_write, title="Write", icon=":material/edit_note:", url_path="write"),
    "qa": st.Page(page_qa, title="Q&A on text", icon=":material/quiz:", url_path="qa"),
    "issues": st.Page(page_issues, title="Issue detector", icon=":material/bug_report:",
                      url_path="issues"),
    "history": st.Page(page_history, title="History", icon=":material/history:", url_path="history"),
}

st.navigation(list(PAGES.values()), position="top").run()
