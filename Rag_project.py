# ==============================================
# 📘 RAG Chatbot
# Description: Document-based Q&A using RAG + Flan-T5
# ==============================================

import streamlit as st
from langchain_community.document_loaders import TextLoader, Docx2txtLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import tempfile
import os
from io import StringIO

# Optional Imports
try:
    import docx
except ImportError:
    docx = None

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None


# ==============================================
# 🔧 Utility Functions
# ==============================================

def read_txt(file):
    """Read text from a TXT file"""
    return file.read().decode("utf-8")


def read_docx(file):
    """Read text from a DOCX file"""
    if not docx:
        return "python-docx is not installed."
    doc = docx.Document(file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text


def read_pdf(file):
    """Read text from a PDF file"""
    if not PyPDF2:
        return "PyPDF2 is not installed."
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text


def load_document(file):
    """Load document content based on file extension"""
    filename = file.name
    if filename.endswith(".txt"):
        return read_txt(file)
    elif filename.endswith((".doc", ".docx")):
        return read_docx(file)
    elif filename.endswith(".pdf"):
        return read_pdf(file)
    else:
        return "Unsupported file type."


# ==============================================
# 💬 Streamlit UI Setup
# ==============================================

st.set_page_config(page_title=" RAG Chatbot", layout="wide")
st.title("📚  RAG Chatbot")
st.write("Upload your document and ask questions about it!")

uploaded_file = st.file_uploader("📤 upload.txt", type=["txt", "docx", "doc", "pdf"])
rag_ready = False 



# ==============================================
# 📂 Document Reading
# ==============================================

if uploaded_file:
    with st.spinner("📖 Reading and processing document..."):
        file_text = load_document(uploaded_file)

    # Check if file successfully read
    if not file_text or file_text.startswith("Unsupported") or "not installed" in file_text:
        st.error(f"❌ Error reading file: {file_text}")
    else:
        st.success("✅ Document uploaded and text extracted successfully!")
        rag_ready = True
else:
    st.info("📥 Please upload a document to begin.")


# ==============================================
# 🧠 Text Splitting + Embeddings + Vector DB
# ==============================================

if rag_ready:
    with st.spinner("🔍 Splitting text for retrieval..."):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = splitter.split_text(file_text)
    st.info(f"📄 {len(docs)} document chunks created.")

    with st.spinner("⚙️ Generating embeddings and creating FAISS index..."):
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})

        vectordb = FAISS.from_texts(docs, embeddings)
    st.success("✅ FAISS Vector Database ready!")


    # ==============================================
    # 🤖 Load LLM (Flan-T5)
    # ==============================================
    @st.cache_resource(show_spinner="🚀 Loading Flan-T5 model...")
    def get_model():
        model_name = "google/flan-t5-large"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=700)
        return pipe

    gen_pipe = get_model()


    # ==============================================
    # 💬 Chat Interface
    # ==============================================

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.text_input("💭 Ask a question about your document:", key="input")
    send = st.button("Send")

    if send and user_input:
        # Retrieve context
        with st.spinner("🔎 Retrieving relevant context..."):
            retrieved_docs = vectordb.similarity_search(user_input, k=4)
            context = "\n".join([doc.page_content if hasattr(doc, "page_content") else doc for doc in retrieved_docs])

        # Build prompt
        prompt = (
            f"You are a helpful assistant. Answer based on the following context:\n"
            f"{context}\n\n"
            f"Question: {user_input}\n"
            f"Answer:"
        )

        # Generate response
        with st.spinner("🧠 Generating answer..."):
            try:
                response = gen_pipe(prompt)
                answer = response[0]["generated_text"] if isinstance(response, list) else response
            except Exception as e:
                answer = f"⚠️ LLM generation error: {e}"

        # Save chat history
        st.session_state.chat_history.append((user_input, answer))
        st.rerun()

    # ==============================================
    # 🗂️ Display Chat History
    # ==============================================

    if st.session_state.chat_history:
        st.subheader("💬 Chat History")
        for q, a in reversed(st.session_state.chat_history):
            st.markdown(f"**🧍‍♂️ You:** {q}")
            st.markdown(f"**🤖 Bot:** {a}")
            st.markdown("---")
