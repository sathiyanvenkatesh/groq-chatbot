# ============================================================
# COMPLETE GENERATIVE AI TEXT ASSISTANT
# Python + Streamlit + Groq + Hugging Face
# ============================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import torch
import re

from groq import Groq
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Text Assistant",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "activity" not in st.session_state:
    st.session_state.activity = []

if "summary_result" not in st.session_state:
    st.session_state.summary_result = ""

if "content_result" not in st.session_state:
    st.session_state.content_result = ""

if "grammar_result" not in st.session_state:
    st.session_state.grammar_result = ""


# ============================================================
# 3. CACHED MODEL LOADING
# ============================================================

@st.cache_resource
def load_hf_summarizer():

    return pipeline(
        "summarization",
        model="mustehsanisraroo/summarizer",
        device=0 if torch.cuda.is_available() else -1
    )


@st.cache_resource
def load_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# 4. SIDEBAR SETTINGS (navigation menu is in the top bar)
# ============================================================

st.sidebar.subheader("⚙️ Settings")

api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    placeholder="Enter your Groq API key"
)

model_name = st.sidebar.selectbox(
    "Model",
    [
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant"
    ]
)

temperature = st.sidebar.slider(
    "Creativity (Temperature)",
    min_value=0.0,
    max_value=1.0,
    value=0.3,
    step=0.1
)

st.sidebar.caption(f"Selected model: {model_name}")

if api_key:
    st.sidebar.success("API key entered")
else:
    st.sidebar.info("Enter your Groq API key to use Groq features.")


# ============================================================
# 5. GROQ API FUNCTION
# ============================================================

def get_ai_response(prompt, system_message="You are a helpful AI assistant."):

    if not api_key:
        raise ValueError("Please enter your Groq API key in Settings.")

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(

        model=model_name,

        messages=[
            {
                "role": "system",
                "content": system_message
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=temperature
    )

    return response.choices[0].message.content


# ============================================================
# 6. ACTIVITY TRACKER
# ============================================================

def record_activity(task):

    st.session_state.activity.append(task)


# ============================================================
# 7. DASHBOARD
# ============================================================

def page_dashboard():
    st.title("🤖 AI Text Assistant")

    st.caption("Powered by Groq and Hugging Face")

    st.write(
        "Welcome! Use this application to ask questions, "
        "summarize text, generate content and correct grammar."
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("AI Tasks Completed", len(st.session_state.activity))

    c2.metric("Chat Messages", len(st.session_state.chat_history))

    c3.metric(
        "Summaries",
        st.session_state.activity.count("Summarize Text")
    )

    c4.metric(
        "Content Generated",
        st.session_state.activity.count("Generate Content")
    )

    st.subheader("Available Applications")

    col1, col2 = st.columns(2)

    with col1:
        st.info("💬 Ask a Question\n\nAsk questions using an AI Agent.")

        st.info("📝 Summarize Text\n\nSummarize long paragraphs and articles.")

    with col2:
        st.info("✍️ Generate Content\n\nCreate blogs, emails and articles.")

        st.info("📝 Correct Grammar\n\nImprove spelling and grammar.")


# ============================================================
# 8. ASK A QUESTION - AI AGENT
# ============================================================

def page_ask_question():
    st.title("🤖 AI Agent")

    st.caption("Ask questions and interact with your AI assistant.")

    role = st.sidebar.selectbox(
        "Select Role (Demo)",
        [
            "general assistant",
            "analyst",
            "teacher",
            "Python developer",
            "content writer"
        ]
    )

    st.subheader("Model")

    st.write(model_name)

    if st.button("🗑️ Clear Chat"):

        st.session_state.chat_history = []

        st.rerun()

    st.subheader("Example Questions")

    examples = [
        "What is Artificial Intelligence?",
        "Explain Machine Learning",
        "What is Generative AI?",
        "Explain Python decorators"
    ]

    cols = st.columns(4)

    for i, example in enumerate(examples):

        if cols[i].button(example, key=f"example_{i}"):

            st.session_state.pending_question = example

    # Display previous conversation

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Get example question or user input

    default_question = st.session_state.pop(
        "pending_question",
        ""
    )

    question = st.chat_input("Ask about anything...")

    if default_question:
        question = default_question

    if question:

        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question
            }
        )

        try:

            conversation = [
                {
                    "role": "system",
                    "content": (
                        f"You are a {role}. "
                        "Give accurate and clear answers."
                    )
                }
            ]

            conversation.extend(
                st.session_state.chat_history[-11:]
            )

            if not api_key:
                raise ValueError("Enter your Groq API key in Settings.")

            client = Groq(api_key=api_key)

            response = client.chat.completions.create(
                model=model_name,
                messages=conversation,
                temperature=temperature
            )

            answer = response.choices[0].message.content

            with st.chat_message("assistant"):
                st.markdown(answer)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

            record_activity("Ask a Question")

        except Exception as e:

            st.error(f"Error: {e}")


# ============================================================
# 9. SUMMARIZE TEXT
# ============================================================

def page_summarize():
    st.title("📝 Paragraph Summarizer")

    st.caption("Summarize long paragraphs using AI.")

    st.subheader("Enter text to summarize")

    input_text = st.text_area(
        "Text:",
        height=250,
        placeholder="Paste your paragraph or article here..."
    )

    st.caption(
        f"{len(input_text)} characters | "
        f"{len(input_text.split())} words"
    )

    summarizer_backend = st.radio(
        "Select Summarization Model",
        [
            "Groq LLM",
            "Hugging Face Summarizer"
        ],
        horizontal=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        max_length = st.slider(
            "Max Length",
            min_value=50,
            max_value=300,
            value=150
        )

    with col2:

        min_length = st.slider(
            "Min Length",
            min_value=10,
            max_value=100,
            value=30
        )

    with col3:

        beam_size = st.selectbox(
            "Beam Size",
            [1, 2, 3, 4, 5],
            index=1
        )

    summary_type = st.selectbox(
        "Choose Summary Style",
        [
            "Short Summary",
            "Detailed Summary",
            "Bullet Points",
            "Simple Language",
            "Executive Summary"
        ]
    )

    if summarizer_backend == "Groq LLM":

        st.info(
            "Groq uses prompt instructions and does not support "
            "Hugging Face beam search. Length settings are "
            "approximate word targets in this mode."
        )

    else:

        st.info(
            "Hugging Face mode uses max length, min length "
            "and beam size as generation parameters."
        )

    col1, col2 = st.columns(2)

    generate_clicked = col1.button(
        "🚀 Generate Summary",
        type="primary",
        use_container_width=True
    )

    debug_clicked = col2.button(
        "🐛 Debug Generation",
        use_container_width=True
    )

    if debug_clicked:

        st.subheader("Generation Debug Information")

        st.write("Selected backend:", summarizer_backend)

        st.write("Selected summary style:", summary_type)

        st.write("Maximum length:", max_length)

        st.write("Minimum length:", min_length)

        st.write("Beam size:", beam_size)

        st.write("Input words:", len(input_text.split()))

        st.write("Input characters:", len(input_text))

        if min_length >= max_length:
            st.error("Minimum length must be smaller than maximum length.")

        elif not input_text.strip():
            st.warning("No input text provided.")

        else:
            st.success("Input and generation settings validated.")

    if generate_clicked:

        if not input_text.strip():

            st.warning("Please enter some text.")

        elif min_length >= max_length:

            st.error("Minimum length must be smaller than maximum length.")

        else:

            try:

                with st.spinner("Generating summary..."):

                    if summarizer_backend == "Groq LLM":

                        prompt = f"""
                        Summarize the following text.

                        Summary Style: {summary_type}

                        Maximum approximate words: {max_length}

                        Minimum approximate words: {min_length}

                        Instructions:
                        - Preserve the original meaning.
                        - Do not invent facts.
                        - Avoid repetition.
                        - Follow the selected summary style.

                        Input:
                        {input_text}
                        """

                        summary = get_ai_response(
                            prompt,
                            "You are an expert text summarization assistant."
                        )

                    else:

                        summarizer = load_hf_summarizer()

                        # Hugging Face models have input token limits.
                        # Split long text into manageable word chunks.

                        words = input_text.split()

                        chunks = []

                        for i in range(0, len(words), 350):

                            chunks.append(
                                " ".join(words[i:i + 350])
                            )

                        partial_summaries = []

                        for chunk in chunks:

                            result = summarizer(
                                chunk,
                                max_length=max_length,
                                min_length=min_length,
                                num_beams=beam_size,
                                do_sample=False,
                                truncation=True
                            )

                            partial_summaries.append(
                                result[0]["summary_text"]
                            )

                        summary = "\n\n".join(partial_summaries)

                        if summary_type == "Bullet Points":
                            summary = get_ai_response(
                                "Convert this summary into clear bullet points:\n"
                                + summary,
                                "You format summaries into bullet points."
                            ) if api_key else "\n".join(
                                "- " + line.strip()
                                for line in summary.split(".")
                                if line.strip()
                            )

                        elif summary_type != "Short Summary":
                            if api_key:
                                summary = get_ai_response(
                                    f"Rewrite this summary in {summary_type} style:\n{summary}",
                                    "You are a professional summarization assistant."
                                )

                st.session_state.summary_result = summary

                record_activity("Summarize Text")

                st.success("Summary generated successfully!")

            except Exception as e:

                st.error(f"Summarization error: {e}")

    if st.session_state.summary_result:

        st.divider()

        st.subheader("📌 Generated Summary")

        st.markdown(st.session_state.summary_result)

        original_words = len(input_text.split())

        summary_words = len(
            st.session_state.summary_result.split()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Original Words", original_words)

        c2.metric("Summary Words", summary_words)

        reduction = (
            (original_words - summary_words) / original_words * 100
        ) if original_words else 0

        c3.metric("Text Reduction", f"{reduction:.1f}%")

        st.download_button(
            "⬇️ Download Summary",
            data=st.session_state.summary_result,
            file_name="summary.txt",
            mime="text/plain"
        )


# ============================================================
# 10. GENERATE CONTENT
# ============================================================

def page_generate_content():
    st.title("✍️ AI Content Generator")

    content_type = st.selectbox(
        "Select Content Type",
        [
            "Blog",
            "Article",
            "Email",
            "Assignment",
            "Essay",
            "Social Media Post",
            "Product Description"
        ]
    )

    topic = st.text_area(
        "Enter your topic or instructions",
        height=150
    )

    col1, col2 = st.columns(2)

    with col1:

        tone = st.selectbox(
            "Writing Tone",
            [
                "Professional",
                "Academic",
                "Simple",
                "Creative",
                "Friendly"
            ]
        )

    with col2:

        length = st.selectbox(
            "Content Length",
            ["Short", "Medium", "Long"]
        )

    if st.button("Generate Content", type="primary"):

        if not topic.strip():

            st.warning("Enter a topic.")

        else:

            try:

                prompt = f"""
                Create a {content_type}.

                Topic: {topic}

                Tone: {tone}

                Length: {length}

                Use appropriate headings and structure.
                """

                with st.spinner("Generating content..."):

                    result = get_ai_response(
                        prompt,
                        "You are an expert content writer."
                    )

                st.session_state.content_result = result

                record_activity("Generate Content")

                st.success("Content generated!")

            except Exception as e:

                st.error(f"Error: {e}")

    if st.session_state.content_result:

        st.subheader("Generated Content")

        st.markdown(st.session_state.content_result)

        st.download_button(
            "Download Content",
            st.session_state.content_result,
            file_name="generated_content.txt"
        )


# ============================================================
# 11. CORRECT GRAMMAR
# ============================================================

def page_correct_grammar():
    st.title("📝 AI Grammar Corrector")

    input_text = st.text_area(
        "Enter text to correct:",
        height=250
    )

    if st.button("Correct Grammar", type="primary"):

        if not input_text.strip():

            st.warning("Please enter text.")

        else:

            try:

                prompt = f"""
                Correct grammar, spelling and punctuation.

                Improve sentence clarity.

                Preserve original meaning.
                Do not add unnecessary information.

                Text:
                {input_text}
                """

                with st.spinner("Correcting grammar..."):

                    result = get_ai_response(
                        prompt,
                        "You are an expert English proofreader."
                    )

                st.session_state.grammar_result = result

                record_activity("Correct Grammar")

                st.success("Grammar corrected!")

            except Exception as e:

                st.error(f"Error: {e}")

    if st.session_state.grammar_result:

        st.subheader("Corrected Text")

        st.markdown(st.session_state.grammar_result)

        st.download_button(
            "Download Corrected Text",
            st.session_state.grammar_result,
            file_name="corrected_text.txt"
        )


# ============================================================
# 12. CHARTS
# ============================================================

def page_charts():
    st.title("📊 AI Assistant Analytics")

    st.write("Visualize application activity.")

    activity_counts = pd.Series(
        st.session_state.activity
    ).value_counts()

    if not activity_counts.empty:

        df = activity_counts.reset_index()

        df.columns = ["Task", "Count"]

        fig = px.bar(
            df,
            x="Task",
            y="Count",
            title="AI Tasks Completed",
            text="Count"
        )

        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.pie(
            df,
            names="Task",
            values="Count",
            title="Task Distribution"
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(df, use_container_width=True)

    else:

        st.info("Complete some AI tasks to generate charts.")


# ============================================================
# 13. SEMANTIC SEARCH
# ============================================================

def page_semantic_search():
    st.title("🔍 Semantic Search")

    st.write(
        "Search your documents using sentence embeddings. "
        "The application ranks text chunks by meaning similarity."
    )

    documents = st.text_area(
        "Enter documents (separate documents using ---):",
        height=250,
        placeholder=(
            "Document 1: Artificial Intelligence...\n"
            "---\n"
            "Document 2: Machine Learning..."
        )
    )

    query = st.text_input(
        "Enter your search query:",
        placeholder="Example: How do machines learn from data?"
    )

    if st.button("Search Documents", type="primary"):

        if not documents.strip() or not query.strip():

            st.warning("Enter documents and a search query.")

        else:

            try:

                with st.spinner("Creating embeddings and searching..."):

                    chunks = [
                        item.strip()
                        for item in re.split(
                            r"\n\s*---\s*\n",
                            documents
                        )
                        if item.strip()
                    ]

                    embedding_model = load_embedding_model()

                    document_embeddings = embedding_model.encode(
                        chunks
                    )

                    query_embedding = embedding_model.encode(
                        [query]
                    )

                    scores = cosine_similarity(
                        query_embedding,
                        document_embeddings
                    )[0]

                    results = sorted(
                        zip(chunks, scores),
                        key=lambda x: x[1],
                        reverse=True
                    )

                st.subheader("Search Results")

                for index, (document, score) in enumerate(
                    results[:5], start=1
                ):

                    with st.container(border=True):

                        st.markdown(f"**Result {index}**")

                        st.write(document)

                        st.progress(float(score))

                        st.caption(
                            f"Similarity score: {score:.4f}"
                        )

            except Exception as e:

                st.error(f"Semantic search error: {e}")


# ============================================================
# 14. TOP NAVIGATION BAR
# ============================================================

pages = [
    st.Page(page_dashboard, title="Dashboard",
            icon=":material/dashboard:", url_path="dashboard", default=True),
    st.Page(page_ask_question, title="Ask a question",
            icon=":material/chat:", url_path="ask"),
    st.Page(page_summarize, title="Summarize",
            icon=":material/summarize:", url_path="summarize"),
    st.Page(page_generate_content, title="Generate content",
            icon=":material/edit_note:", url_path="generate"),
    st.Page(page_correct_grammar, title="Grammar",
            icon=":material/spellcheck:", url_path="grammar"),
    st.Page(page_charts, title="Charts",
            icon=":material/bar_chart:", url_path="charts"),
    st.Page(page_semantic_search, title="Semantic search",
            icon=":material/search:", url_path="search"),
]

current_page = st.navigation(pages, position="top")
current_page.run()


# ============================================================
# 15. FOOTER
# ============================================================
st.divider()
st.caption(
    "Generative AI Text Assistant | "
    "Python | Streamlit | Groq | Hugging Face"
)
