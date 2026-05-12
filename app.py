import streamlit as st
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

st.title("PDF RAG Chatbot")

loader = PyPDFLoader("data/sample.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

documents = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    persist_directory="chroma_db"
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

query = st.text_input("Ask from PDF")

if query:
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n".join([d.page_content for d in docs])

    response = llm.invoke(
        f"Answer using this context:\n{context}\n\nQuestion:{query}"
    )

    st.write(response.content)