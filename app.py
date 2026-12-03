
import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq

from rag import (
    extract_text,
    split_text,
    create_vector_store,
    search_documents
)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Chatbot")
st.write("Upload PDF documents and ask questions or generate summaries.")

# Groq API configuration
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Add GROQ_API_KEY to your .env file.")
    st.stop()

client = Groq(api_key=api_key)

# Initialize session state
defaults = {
    "vectorizer": None,
    "vectors": None,
    "chunks": None,
    "messages": [],
    "processed": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Function to generate AI response
def generate_answer(question, context):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an intelligent PDF assistant. "
                    "Answer using only the supplied document context. "
                    "For summaries, organize the answer into headings, "
                    "key points, important concepts and conclusions. "
                    "Do not invent information. If information is missing, "
                    "clearly say so."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Document context:\n{context}\n\n"
                    f"Question: {question}"
                )
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content or "No answer was generated."


# Sidebar
st.sidebar.header("📂 Upload PDF Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button("Process PDFs", type="primary"):

    if uploaded_files:

        with st.spinner("Processing your PDF documents..."):

            try:
                text = extract_text(uploaded_files)

                if not text.strip():
                    st.sidebar.error(
                        "No readable text found. Your PDF may be scanned."
                    )
                    st.session_state.processed = False

                else:
                    chunks = split_text(text)

                    if not chunks:
                        st.sidebar.error("Could not create text chunks.")
                        st.session_state.processed = False

                    else:
                        vectorizer, vectors, chunks = create_vector_store(chunks)

                        st.session_state.vectorizer = vectorizer
                        st.session_state.vectors = vectors
                        st.session_state.chunks = chunks
                        st.session_state.messages = []
                        st.session_state.processed = True

                        st.sidebar.success(
                            f"Successfully processed {len(chunks)} chunks!"
                        )

            except Exception as e:
                st.sidebar.error(f"Processing error: {str(e)}")
                st.session_state.processed = False

    else:
        st.sidebar.warning("Please upload at least one PDF.")


# Display processing status
if st.session_state.processed:
    st.success(
        f"Your PDF is ready! "
        f"{len(st.session_state.chunks)} text chunks available."
    )


# Summary button
if st.session_state.processed:

    if st.button("📝 Generate PDF Summary"):

        with st.spinner("Generating your PDF summary..."):

            try:
                # Use all document chunks for summary
                all_chunks = st.session_state.chunks

                # Divide context into manageable groups
                batch_size = 5
                summaries = []

                for i in range(0, len(all_chunks), batch_size):

                    batch = all_chunks[i:i + batch_size]
                    context = "\n\n".join(batch)

                    prompt = (
                        "Summarize this section of the uploaded PDF. "
                        "Include its main ideas, important definitions, "
                        "facts and key points. Do not add outside information.\n\n"
                        + context
                    )

                    section_summary = generate_answer(prompt, context)
                    summaries.append(section_summary)

                # Combine section summaries
                combined_summary = "\n\n".join(summaries)

                final_summary = generate_answer(
                    "Create a clear, organized overall summary of the "
                    "document using these section summaries. Include "
                    "main topics, important concepts and conclusions.",
                    combined_summary
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "## 📚 PDF Summary\n\n" + final_summary
                })

                st.rerun()

            except Exception as e:
                st.error(f"Summary generation failed: {str(e)}")


# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
question = st.chat_input("Ask anything about your uploaded PDF...")

if question:

    if not st.session_state.processed:
        st.warning("Please upload and process a PDF first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching your PDF..."):

                try:
                    question_lower = question.lower()

                    summary_words = [
                        "summary",
                        "summarize",
                        "summarise",
                        "overview"
                    ]

                    # Summary requests use all document chunks
                    if any(word in question_lower for word in summary_words):

                        context = "\n\n".join(
                            st.session_state.chunks
                        )[:25000]

                    else:

                        relevant_chunks = search_documents(
                            question,
                            st.session_state.vectorizer,
                            st.session_state.vectors,
                            st.session_state.chunks,
                            top_k=5
                        )

                        context = "\n\n".join(relevant_chunks)

                    if not context.strip():

                        answer = (
                            "I couldn't find relevant information "
                            "in the uploaded PDF documents."
                        )

                    else:

                        answer = generate_answer(question, context)

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")
