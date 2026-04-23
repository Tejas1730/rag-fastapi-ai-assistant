# AI Document Assistant (RAG)

## Overview
This project is a Retrieval-Augmented Generation (RAG) system that allows users to upload documents and query them using AI.

## Features
- Upload PDF documents
- Convert documents into embeddings
- Store using FAISS vector database
- Query using LLM for contextual answers

## Tech Stack
- FastAPI
- LangChain
- FAISS
- HuggingFace Embeddings
- OpenAI (LLM)

## How to Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload