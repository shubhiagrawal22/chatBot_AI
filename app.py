import streamlit as st
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.header("First chatbot")

with st.sidebar:
    st.title("Your docs")
    file = st.file_uploader("Upload your pdf and start your questions", type=["pdf"], accept_multiple_files=False)

#Extract contents and chunk it

if file is not None:
    #extract text
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text+=page.extract_text() + "\n"
    # st.write(text)

    #Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", "", ". "], 
        chunk_size=1000, 
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    st.write(chunks)
