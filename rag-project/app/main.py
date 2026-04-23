from fastapi import FastAPI, UploadFile, File
from app.vector_store import create_vector_store, save_vector_store, load_vector_store
from app.rag_pipeline import build_rag_chain
from app.schemas import QueryRequest
from langchain_community.document_loaders import PyPDFLoader
import os

app = FastAPI()

VECTOR_DB_PATH = "faiss_index"

vector_store = None
qa_chain = None


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global vector_store, qa_chain

    file_path = f"data/{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    vector_store = create_vector_store(documents)
    save_vector_store(vector_store, VECTOR_DB_PATH)

    qa_chain = build_rag_chain(vector_store)

    return {"message": "File processed successfully"}


@app.post("/query")
async def query_rag(request: QueryRequest):
    global qa_chain

    if qa_chain is None:
        vector_store = load_vector_store(VECTOR_DB_PATH)
        qa_chain = build_rag_chain(vector_store)

    result = qa_chain({"query": request.query})

    return {
        "answer": result["result"],
        "sources": [doc.metadata for doc in result["source_documents"]]
    }