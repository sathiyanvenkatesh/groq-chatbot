import os
import subprocess
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Groq Java Code Reviewer",
    page_icon="☕",
    layout="wide",
)

# --- 2. Pydantic Schema for Structured Output ---


class JavaIssue(BaseModel):
    line_number: int = Field(
        description="Approximate line number of the issue")
    severity: Literal["CRITICAL", "WARNING", "SUGGESTION"]
    category: Literal["Concurrency", "NullSafety", "ResourceLeak",
                      "Spring/JPA", "Security", "Performance", "CleanCode"]
    description: str = Field(
        description="Clear explanation of the bug or architectural flaw")
    suggested_fix: str = Field(
        description="Concrete Java code snippet fixing the issue")


class JavaReviewReport(BaseModel):
    summary: str = Field(
        description="High-level summary of the Java code quality")
    issues: list[JavaIssue]

# --- 3. Helper Functions ---


def get_staged_java_diff() -> str:
    """Extracts staged .java changes if run inside a local Git repository."""
    try:
        result = subprocess.run(
            ["git", "diff", "--cached", "-U5", "--", "*.java"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout
    except Exception:
        return ""


def review_java_with_groq(
    code_input: str,
    api_key: str,
    model: str,
    java_version: str,
    is_diff: bool = False,
) -> JavaReviewReport:
    client = Groq(api_key=api_key, timeout=60.0, max_retries=2)

    input_type = "git diff" if is_diff else "Java source file"
    system_prompt = f"""
You are a Principal Java Engineer reviewing a {input_type} targeting {java_version}.
Focus strictly on high-impact JVM and enterprise Java issues:
1. Concurrency: Thread-unsafe state in singleton Spring beans (@Service, @Component), race conditions, or misused parallel streams.
2. NullSafety: Unchecked Optional.get(), missing null checks, or improper @Nullable/@NonNull usage.
3. ResourceLeak: Unclosed InputStream, Connection, Statement, or HTTP clients missing try-with-resources.
4. Spring/JPA: N+1 query loops, missing @Transactional on write operations, field injection (@Autowired on fields), or exposing JPA entities in REST controllers.
5. Security: SQL/JPQL injection via string concatenation, hardcoded secrets, or unsafe deserialization.
6. Performance: Excessive object allocation in tight loops or blocking calls on virtual threads.

Rules:
- Respect the target version ({java_version}). Do not suggest syntax unavailable in {java_version}.
- Ignore minor formatting, whitespace, or missing Javadocs.
"""

    # Ask Groq to reply with JSON matching the JavaReviewReport schema
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Review this Java code:\n\n```java\n{code_input}\n```"},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "java_review_report",
                "schema": JavaReviewReport.model_json_schema(),
            },
        },
        temperature=0.1,
    )
    # Validate the JSON reply into the Pydantic model
    return JavaReviewReport.model_validate_json(response.choices[0].message.content)


# --- 4. Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Loaded from GROQ_API_KEY in your .env. Get a key from console.groq.com",
    )
    model = st.selectbox(
        "Groq Model",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
        help="gpt-oss-120b gives deeper reviews; gpt-oss-20b is faster.",
    )
    java_version = st.selectbox(
        "Target Java Version",
        options=["Java 21 (LTS)", "Java 17 (LTS)", "Java 11 (LTS)", "Java 8"],
        index=0,
    )
    st.divider()
    st.markdown("**Checks Enabled:**\n- Concurrency & Thread Safety\n- Null Safety & Optionals\n- Resource Leaks\n- Spring Boot & JPA\n- Security & Performance")

# --- 5. Main Dashboard UI ---
st.title("☕ AI Java Code Reviewer (Powered by Groq)")
st.write("Analyze Java classes, uploaded files, or staged Git diffs for bugs, security risks, and Spring Boot anti-patterns.")

tab1, tab2, tab3 = st.tabs(
    ["📝 Paste Java Code", "📁 Upload .java File", "🔀 Local Git Staged Diff"])

code_to_review = ""
is_diff_mode = False

with tab1:
    pasted_code = st.text_area(
        "Paste your Java code below:",
        height=300,
        placeholder="public class UserService {\n    @Autowired\n    private UserRepository repo;\n    ...\n}",
    )
    if pasted_code.strip():
        code_to_review = pasted_code

with tab2:
    uploaded_file = st.file_uploader("Choose a .java file", type=["java"])
    if uploaded_file is not None:
        code_to_review = uploaded_file.read().decode("utf-8", errors="ignore")
        st.code(code_to_review, language="java")

with tab3:
    st.info("Reads `git diff --cached` from the directory where Streamlit was launched.")
    if st.button("Load Staged Java Diff"):
        diff_output = get_staged_java_diff()
        if diff_output:
            st.session_state["git_diff"] = diff_output
        else:
            st.warning(
                "No staged .java files found (or not inside a Git repository).")
    if "git_diff" in st.session_state and st.session_state["git_diff"]:
        code_to_review = st.session_state["git_diff"]
        is_diff_mode = True
        st.code(code_to_review, language="diff")

# --- 6. Run Review & Render Results ---
if st.button("🔍 Run Groq Code Review", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please provide a Groq API Key in the sidebar or set GROQ_API_KEY.")
    elif not code_to_review.strip():
        st.warning(
            "Please paste code, upload a file, or load a staged Git diff first.")
    else:
        with st.spinner(f"Analyzing Java code with {model}..."):
            try:
                report = review_java_with_groq(
                    code_input=code_to_review,
                    api_key=api_key,
                    model=model,
                    java_version=java_version,
                    is_diff=is_diff_mode,
                )

                st.divider()
                st.subheader("📋 Review Summary")
                st.write(report.summary)

                # Metrics Bar
                critical_count = sum(
                    1 for i in report.issues if i.severity == "CRITICAL")
                warning_count = sum(
                    1 for i in report.issues if i.severity == "WARNING")
                suggestion_count = sum(
                    1 for i in report.issues if i.severity == "SUGGESTION")

                col1, col2, col3 = st.columns(3)
                col1.metric("🔴 Critical", critical_count)
                col2.metric("🟡 Warnings", warning_count)
                col3.metric("🔵 Suggestions", suggestion_count)

                if not report.issues:
                    st.success(
                        "✅ No issues detected! Your Java code looks solid.")
                else:
                    st.subheader("🛠️ Detected Issues")
                    severity_badges = {
                        "CRITICAL": "🔴 **CRITICAL**",
                        "WARNING": "🟡 **WARNING**",
                        "SUGGESTION": "🔵 **SUGGESTION**",
                    }
                    for issue in report.issues:
                        badge = severity_badges.get(
                            issue.severity, issue.severity)
                        with st.expander(f"{badge} | Line {issue.line_number} — {issue.category}", expanded=True):
                            st.write(issue.description)
                            st.markdown("**Suggested Fix:**")
                            st.code(issue.suggested_fix, language="java")

            except Exception as e:
                st.error(f"API Error: {e}")
