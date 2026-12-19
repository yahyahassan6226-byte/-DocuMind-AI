
import os
from io import BytesIO
from datetime import datetime

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OpenAI API key not found. Check your .env file.")
    st.stop()

client = OpenAI(api_key=api_key)


# ==========================================
# 2. PROFESSIONAL CSS
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }

    [data-testid="stSidebar"] {
        background-color: #101827;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #172554;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .metric-card {
        background: white;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #e5eaf2;
        box-shadow: 0 3px 12px rgba(0,0,0,0.03);
    }

    .metric-label {
        color: #64748b;
        font-size: 13px;
    }

    .metric-value {
        color: #172554;
        font-size: 28px;
        font-weight: 800;
    }

    .section-title {
        color: #172554;
        font-size: 21px;
        font-weight: 700;
        margin-top: 12px;
    }

    .info-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5eaf2;
    }

    div.stButton > button {
        border-radius: 9px;
        font-weight: 600;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 12px;
        padding: 25px 0;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "file_id" not in st.session_state:
    st.session_state.file_id = None

if "page_chunks" not in st.session_state:
    st.session_state.page_chunks = []

if "embeddings" not in st.session_state:
    st.session_state.embeddings = []


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def split_into_chunks(text, chunk_size=1200, overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_embeddings(texts):
    all_embeddings = []

    for start in range(0, len(texts), 100):
        batch = texts[start:start + 100]

        result = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch
        )

        all_embeddings.extend(
            [item.embedding for item in result.data]
        )

    return all_embeddings


def retrieve_chunks(question, page_chunks, embeddings, top_k=10):
    question_embedding = create_embeddings([question])[0]

    vectors = np.array(embeddings, dtype=np.float32)
    query_vector = np.array(question_embedding, dtype=np.float32)

    similarities = (
        vectors @ query_vector
        / (
            np.linalg.norm(vectors, axis=1)
            * np.linalg.norm(query_vector)
            + 1e-10
        )
    )

    best_indices = np.argsort(similarities)[-top_k:][::-1]

    return [page_chunks[i] for i in best_indices]


def answer_question(question):
    selected_chunks = retrieve_chunks(
        question,
        st.session_state.page_chunks,
        st.session_state.embeddings
    )

    context = "\n\n".join([
        f"[Source: Page {item['page']}]\n{item['text']}"
        for item in selected_chunks
    ])

    response = client.responses.create(
        model="gpt-4.1-mini",
        instructions=(
            "You are DocuMind AI, a professional document assistant. "
            "Answer using only the supplied PDF context. "
            "If information is missing, say so. "
            "Cite relevant PDF page numbers for factual answers. "
            "Never invent facts or page numbers. "
            "Use clear and professional formatting."
        ),
        input=(
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            f"USER QUESTION:\n{question}"
        )
    )

    return response.output_text


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 📚 DocuMind AI")
    st.caption("INTELLIGENT DOCUMENT ASSISTANT")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("📊 Dashboard")
    st.markdown("📄 My Documents")
    st.markdown("💬 AI Assistant")

    st.divider()

    st.markdown("### Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Choose a text-based PDF document."
    )

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Python, Streamlit and OpenAI")


# ==========================================
# 6. MAIN DASHBOARD
# ==========================================

st.markdown(
    '<div class="main-title">Welcome to DocuMind AI 👋</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent workspace for understanding PDF documents.'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 7. PROCESS PDF
# ==========================================

if uploaded_file is not None:

    file_id = (
        uploaded_file.name
        + str(uploaded_file.size)
        + str(hash(uploaded_file.getvalue()))
    )

    if st.session_state.file_id != file_id:

        try:
            with st.spinner("Processing your document..."):

                reader = PdfReader(
                    BytesIO(uploaded_file.getvalue())
                )

                page_chunks = []

                for page_number, page in enumerate(
                    reader.pages,
                    start=1
                ):
                    page_text = page.extract_text() or ""

                    for chunk in split_into_chunks(page_text):
                        page_chunks.append({
                            "text": chunk,
                            "page": page_number
                        })

                if not page_chunks:
                    st.warning("No readable text found in this PDF.")
                    st.stop()

                chunks = [
                    item["text"]
                    for item in page_chunks
                ]

                embeddings = create_embeddings(chunks)

                st.session_state.file_id = file_id
                st.session_state.page_chunks = page_chunks
                st.session_state.embeddings = embeddings
                st.session_state.messages = []
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.total_pages = len(reader.pages)

            st.success("Document processed successfully!")

        except Exception as error:
            st.error(f"PDF processing failed: {error}")
            st.stop()


# ==========================================
# 8. DASHBOARD METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">DOCUMENT STATUS</div>
        <div class="metric-value">""" +
        ("Ready" if st.session_state.file_id else "Waiting") +
        """</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    pages = st.session_state.get("total_pages", 0)

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TOTAL PAGES</div>
        <div class="metric-value">{pages}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    questions = len([
        message for message in st.session_state.messages
        if message["role"] == "user"
    ])

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">QUESTIONS ASKED</div>
        <div class="metric-value">{questions}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 9. DOCUMENT INFORMATION
# ==========================================

st.markdown(
    '<div class="section-title">📄 Your Document</div>',
    unsafe_allow_html=True
)

if st.session_state.file_id:

    st.markdown(f"""
    <div class="info-card">
        <strong>📕 {st.session_state.pdf_name}</strong>
        <br><br>
        <span style="color:#64748b">
            {st.session_state.total_pages} pages ·
            {len(st.session_state.page_chunks)} text chunks ·
            Ready for AI search
        </span>
    </div>
    """, unsafe_allow_html=True)

else:
    st.info("Upload a PDF from the sidebar to get started.")


# ==========================================
# 10. AI CHAT
# ==========================================

st.markdown(
    '<div class="section-title">💬 AI Document Assistant</div>',
    unsafe_allow_html=True
)

if st.session_state.file_id:

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("DocuMind AI is thinking..."):

                try:
                    answer = answer_question(question)
                    st.markdown(answer)

                except Exception as error:
                    answer = f"Unable to generate answer: {error}"
                    st.error(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    # Download conversation

    if st.session_state.messages:

        conversation = "\n\n".join([
            f"{message['role'].upper()}:\n{message['content']}"
            for message in st.session_state.messages
        ])

        st.download_button(
            label="⬇️ Download Chat History",
            data=conversation,
            file_name="documind_chat.txt",
            mime="text/plain"
        )

else:

    st.info(
        "Upload a PDF document to start chatting with your AI assistant."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    DocuMind AI · Built with Python, Streamlit and OpenAI
</div>
""", unsafe_allow_html=True)
