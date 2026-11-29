
# # Identify common AI application issues
# # What are the common issues in AI applications?

#     # 1. Invalid API key
#     # 2. Model not found (Error - 404)
#     # 3. Rate limit (Error - 429)
#     # 4. Network Error 
#     # 5. Empty response 
#     # 6. Hallucination 
#     # 7. Poor response 
#     # 8. Slow response 
#     # 9. Token Limit 
#     # 10. Json Error 


# # Five Major categories
#     # 1. API - related problems
#     # 2. AI response problems
#     # 3. Python application problems
#     # 4. Performance problems
#     # 5. Security problems


# import os
# import time
# from dotenv import load_dotenv
# from groq import Groq
# from groq import (
#     AuthenticationError,
#     RateLimitError,
#     NotFoundError,
#     APIConnectionError,
#     APITimeoutError,
#     APIStatusError
# )

# load_dotenv()
# API_KEY = os.getenv("GROQ_API_KEY")
# if not API_KEY:
#     print("ERROR: Groq API key is missing.")
#     print("Please check your .env file.")
#     raise SystemExit
# print("Groq API key loaded successfully!")

# client = Groq(
#     api_key=API_KEY,
#     timeout=30.0,
#     max_retries=2)
# MODEL = "openai/gpt-oss-20b"
# def ask_ai(user_question):
#     try:
#         #Input validation
#         if not user_question.strip():
#             return "Please enter a question."

#         if len(user_question) > 5000:
#             return "Question is too long. Please shorten it."

#         print("\nConnecting to Groq API...")

#         start_time = time.time()

#         response = client.chat.completions.create(

#             model=MODEL,

#             messages=[
#                 {
#                     "role": "system",
#                     "content": """
#                     You are a helpful Python programming tutor.

#                     Follow these instructions:
#                     1. Give accurate answers.
#                     2. Explain concepts in simple language.
#                     3. Use examples wherever possible.
#                     4. If you are unsure, say so.
#                     5. Never invent information.
#                     """
#                 },

#                 {
#                     "role": "user",
#                     "content": user_question
#                 }
#             ],

#             temperature=0.3,
#             max_tokens=1000
#         )

#         end_time = time.time()

#         # Extract AI response
#         answer = response.choices[0].message.content

#         # Check empty response
#         if not answer or not answer.strip():
#             return "AI returned an empty response."

#         # Display performance
#         print("\nResponse generated successfully!")

#         print(
#             "Response time:",
#             round(end_time - start_time, 2),
#             "seconds"
#         )

#         print(
#             "Tokens used:",
#             response.usage.total_tokens
#         )
#         return answer


#     except AuthenticationError:
#         return "ERROR: Invalid Groq API key."

#     except NotFoundError:
#         return "ERROR: Model not found. Check the model name."

#     except RateLimitError:
#         return "ERROR: API rate limit exceeded. Try again later."

#     except APITimeoutError:
#         return "ERROR: API request timed out."

#     except APIConnectionError:
#         return "ERROR: Unable to connect. Check your internet."

#     except APIStatusError as e:
#         return f"Groq API error: {e.status_code}"

#     except Exception as e:
#         return f"Unexpected error: {str(e)}"


# print("\n================================")
# print("     GROQ AI CHATBOT")
# print("================================")

# print("Type 'exit' to close the chatbot.")

# while True:
#     question = input("\nYou: ")
#     if question.lower().strip() == "exit":
#         print("Thank you for using the AI chatbot!")
#         break

#     answer = ask_ai(question)

#     print("\nAI:", answer)





# Using Streamlit

import os
import time
import streamlit as st
import groq
from groq import Groq
from dotenv import load_dotenv

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Application Issue Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI Application Issue Detector")

st.write(
    "Identify and understand common problems "
    "in AI applications using Groq API."
)

st.divider()

# ==========================================
# 2. LOAD API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:

    st.error(
        "API Key Missing! Please add GROQ_API_KEY "
        "to your .env file."
    )

    st.stop()

# Disable automatic retries for this learning demo
# so that we can clearly demonstrate error handling.
client = Groq(
    api_key=api_key,
    max_retries=0,
    timeout=30.0
)

MODEL_NAME = "openai/gpt-oss-20b"

# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.header("Application Settings")

st.sidebar.write("AI Provider: Groq")

st.sidebar.write(f"Model: {MODEL_NAME}")

st.sidebar.info(
    "This application demonstrates API errors, "
    "input validation and response monitoring."
)

# ==========================================
# 4. USER INPUT
# ==========================================

st.subheader("Ask Your AI Assistant")

question = st.text_area(
    "Enter your question:",
    placeholder="Example: Explain Artificial Intelligence",
    height=120
)

# ==========================================
# 5. INPUT VALIDATION
# ==========================================

def validate_input(user_question):

    if not user_question.strip():

        return False, "Question cannot be empty."

    if len(user_question) > 5000:

        return False, "Question is too long. Maximum 5000 characters."

    return True, "Input validation successful."


# ==========================================
# 6. ERROR HANDLING FUNCTION
# ==========================================

def handle_error(error):

    if isinstance(error, groq.AuthenticationError):

        return (
            "Authentication Error (401)",
            "Your Groq API key is invalid. "
            "Check your .env file and API key."
        )

    elif isinstance(error, groq.PermissionDeniedError):

        return (
            "Permission Error (403)",
            "Your account does not have permission "
            "to access this resource."
        )

    elif isinstance(error, groq.NotFoundError):

        return (
            "Model Not Found (404)",
            "The requested model or resource was not found. "
            "Check the model name."
        )

    elif isinstance(error, groq.RateLimitError):

        return (
            "Rate Limit Error (429)",
            "Too many requests or tokens. "
            "Wait and try again later."
        )

    elif isinstance(error, groq.APIConnectionError):

        return (
            "Network Connection Error",
            "Could not connect to Groq. "
            "Check your internet connection."
        )

    elif isinstance(error, groq.APITimeoutError):

        return (
            "Request Timeout",
            "The API request took too long. "
            "Try again later."
        )

    elif isinstance(error, groq.APIStatusError):

        return (
            f"API Error ({error.status_code})",
            "Groq returned an API error. "
            "Check your request and model settings."
        )

    else:

        return (
            "Unexpected Application Error",
            "Something went wrong. Check the application logs."
        )


# ==========================================
# 7. GENERATE AI RESPONSE
# ==========================================

def generate_response(user_question):

    start_time = time.time()

    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI teacher. "
                    "Explain concepts clearly and accurately. "
                    "If you are uncertain, say so. "
                    "Do not invent facts."
                )
            },

            {
                "role": "user",
                "content": user_question
            }
        ],

        temperature=0.3,

        max_completion_tokens=1000
    )

    end_time = time.time()

    elapsed_time = round(end_time - start_time, 2)

    answer = response.choices[0].message.content

    # Check for empty response
    if not answer or not answer.strip():

        raise ValueError("AI returned an empty response.")

    # Extract token usage
    total_tokens = (
        response.usage.total_tokens
        if response.usage else 0
    )

    return answer, elapsed_time, total_tokens


# ==========================================
# 8. CHECK RESPONSE QUALITY
# ==========================================

def check_response(answer):

    problems = []

    if len(answer.split()) < 10:

        problems.append("Response is unusually short.")

    if len(answer) < 30:

        problems.append("Response may be incomplete.")

    return problems


# ==========================================
# 9. APPLICATION EXECUTION
# ==========================================

if st.button("🚀 Test AI Application", type="primary"):

    # Step 1: Validate input

    valid, message = validate_input(question)

    if not valid:

        st.error(message)

    else:

        st.success(message)

        # Step 2: Call Groq API

        try:

            with st.spinner("Connecting to Groq API..."):

                answer, elapsed_time, total_tokens = (
                    generate_response(question)
                )

            st.success("AI response generated successfully!")

            # Step 3: Display answer

            st.subheader("🤖 AI Response")

            st.markdown(answer)

            # Step 4: Check output quality

            problems = check_response(answer)

            st.subheader("🔍 Response Quality Check")

            if problems:

                for problem in problems:

                    st.warning(problem)

            else:

                st.success("Basic response checks passed.")

            # Step 5: Performance monitoring

            st.subheader("📊 Performance Monitoring")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Response Time",
                f"{elapsed_time} sec"
            )

            col2.metric(
                "Total Tokens",
                total_tokens
            )

            col3.metric(
                "Response Words",
                len(answer.split())
            )

        except ValueError as error:

            st.error(f"Output Error: {error}")

        except groq.APIError as error:

            title, message = handle_error(error)

            st.error(title)

            st.warning(message)

            # Show technical status code when available
            if isinstance(error, groq.APIStatusError):

                st.caption(
                    f"Technical status code: {error.status_code}"
                )

        except Exception as error:

            st.error("Unexpected Python application error.")

            st.caption(f"Error details: {str(error)}")


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Built with Python | Streamlit | Groq API"
)

st.caption(
    "Learning Project: Identifying Common Issues "
    "in AI Applications"
)


