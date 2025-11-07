"""
Retriever module for RAG (Retrieval-Augmented Generation).

This module sets up the vector store and retriever for document retrieval.
"""
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from config import Paths, RetrieverSettings


# Initialize embeddings
embeddings = OpenAIEmbeddings()

# Load vector store from configured path
vector_store = FAISS.load_local(
    str(Paths.VECTOR_STORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)

# Create retriever with configured settings
retriever = vector_store.as_retriever(
    search_type=RetrieverSettings.SEARCH_TYPE,
    search_kwargs={"k": RetrieverSettings.TOP_K}
)