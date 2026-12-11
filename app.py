
import os
import streamlit as st
import pdfplumber

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")

# Streamlit page configuration
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚"
)

st.title("📚 Chat with your PDF")

# Check API key
if not GOOGLE_API_KEY:
    st.error("Google API key not found. Please check your .env file.")
    st.stop()

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# Initialize Hugging Face embeddings
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# Initialize Gemini
@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )


embeddings = get_embeddings()
llm = get_llm()


# Sidebar
with st.sidebar:
    st.title("Your Documents")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    process_button = st.button(
        "Process PDF",
        type="primary",
        disabled=uploaded_file is None
    )


# Process PDF
if process_button and uploaded_file is not None:

    try:
        with st.spinner("Extracting PDF text..."):

            documents = []

            with pdfplumber.open(uploaded_file) as pdf:

                for page_number, page in enumerate(pdf.pages):

                    page_text = page.extract_text() or ""

                    if page_text.strip():
                        documents.append({
                            "text": page_text,
                            "page": page_number + 1
                        })

            if not documents:
                st.error("No readable text found in this PDF.")
                st.stop()

        with st.spinner("Splitting document into chunks..."):

            text_splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", " ", ""],
                chunk_size=1000,
                chunk_overlap=200
            )

            from langchain_core.documents import Document

            langchain_docs = [
                Document(
                    page_content=doc["text"],
                    metadata={"page": doc["page"]}
                )
                for doc in documents
            ]

            chunks = text_splitter.split_documents(langchain_docs)

            st.write(f"Total chunks: {len(chunks)}")

        with st.spinner("Creating FAISS vector database..."):

            vector_store = FAISS.from_documents(
                chunks,
                embeddings
            )

            st.session_state.vector_store = vector_store
            st.session_state.messages = []
            st.session_state.processed_file = uploaded_file.name

        st.success("PDF processed successfully!")

    except Exception as e:
        st.error(f"Error processing PDF: {e}")


# Chat section
if st.session_state.vector_store is not None:

    st.subheader("Ask questions about your PDF")

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User question
    user_question = st.chat_input(
        "Ask something about your PDF..."
    )

    if user_question:

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Searching your PDF..."):

                    retriever = st.session_state.vector_store.as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": 4}
                    )

                    relevant_docs = retriever.invoke(user_question)

                    context = "\n\n".join(
                        doc.page_content
                        for doc in relevant_docs
                    )

                    prompt = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            """You are a helpful assistant answering
                            questions based only on the PDF context.

                            Guidelines:
                            1. Give clear and complete answers.
                            2. Include relevant details and examples.
                            3. Do not use outside knowledge.
                            4. Do not make up information.
                            5. If the answer is missing, say you
                            could not find it in the PDF.

                            PDF Context:
                            {context}
                            """
                        ),
                        ("human", "{question}")
                    ])

                    chain = (
                        {
                            "context": lambda question: context,
                            "question": RunnablePassthrough()
                        }
                        | prompt
                        | llm
                        | StrOutputParser()
                    )

                    response = chain.invoke(user_question)

                    st.markdown(response)

                    # Display source pages
                    source_pages = sorted(set(
                        doc.metadata.get("page")
                        for doc in relevant_docs
                        if doc.metadata.get("page") is not None
                    ))

                    st.caption(
                        "Source pages: " +
                        ", ".join(map(str, source_pages))
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response
                    })

            except Exception as e:
                st.error(f"Error generating answer: {e}")

else:
    st.info(
        "Upload a PDF and click Process PDF to start chatting."
    )
