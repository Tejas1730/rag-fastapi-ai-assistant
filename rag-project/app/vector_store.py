from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from app.config import EMBEDDING_MODEL

def create_vector_store(docs):
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(docs, embeddings)
    return vector_store

def load_vector_store(path="faiss_index"):
    return FAISS.load_local(path, OpenAIEmbeddings())

def save_vector_store(vector_store, path="faiss_index"):
    vector_store.save_local(path)