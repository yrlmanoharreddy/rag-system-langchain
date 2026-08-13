# RAG System with LangChain and Chroma

A retrieval-augmented generation pipeline that answers questions over a local PDF document collection by combining a Chroma vector store, HuggingFace embeddings, and a Groq-hosted LLM through LangChain's `RetrievalQA` chain.

## Problem

An LLM on its own cannot answer questions about documents it was never trained on. This project builds a small end-to-end RAG pipeline that ingests a folder of PDFs, embeds them into a vector store, and answers natural-language questions by retrieving the most relevant chunks and grounding the LLM's answer in them, with the source documents returned alongside the answer for traceability.

## Architecture

```mermaid
flowchart LR
PDFs[PDF Documents] --> Loader[DirectoryLoader + PyPDFLoader]
Loader --> Splitter[CharacterTextSplitter]
Splitter --> Embeddings[HuggingFace Embeddings]
Embeddings --> VectorStore[(Chroma Vector Store)]
Query[User Question] --> Retriever
VectorStore --> Retriever
Retriever --> QAChain[RetrievalQA Chain]
QAChain --> LLM[Groq Llama 3.3 70B]
LLM --> Answer[Answer + Source Documents]
```

Ingestion and retrieval are split into two notebooks so the vector store only needs to be rebuilt when the source documents change, while retrieval and question answering can be iterated on independently against the persisted Chroma database.

## Tech Stack

The pipeline uses LangChain's community document loaders (`DirectoryLoader`, `PyPDFLoader`) and `CharacterTextSplitter`, `langchain-huggingface` for embeddings, `langchain-chroma` for the vector store, and `langchain-groq` with the `llama-3.3-70b-versatile` model for generation. Retrieval and answering are orchestrated with LangChain's `RetrievalQA` chain.

## How It Works

The ingestion notebook loads every PDF in the documents folder, splits each document into overlapping character-based chunks (2000 characters with a 500-character overlap), embeds the chunks with a HuggingFace embedding model, and persists the resulting vectors to a Chroma collection on disk. The retrieval notebook reopens that same Chroma collection, wraps it in a retriever, and uses a `RetrievalQA` chain to combine retrieved chunks with a Groq LLM call, returning both the generated answer and the metadata of the source documents that were used.

## Key Features

The project demonstrates a full ingest-then-retrieve RAG pipeline rather than a single script, chunking with overlap to preserve context across chunk boundaries, and returning source documents alongside the generated answer so responses can be traced back to the original PDF pages.

## API Flow

A PDF folder is loaded and chunked once during ingestion and written to a persisted Chroma collection. At query time, a natural-language question is embedded, the Chroma retriever returns the most similar chunks, `RetrievalQA` assembles those chunks into a prompt for the Groq LLM, and the chain returns the generated answer together with the source document metadata for each chunk that was used.

## Setup

```bash
git clone https://github.com/yrlmanoharreddy/rag-system-langchain.git
cd rag-system-langchain
uv sync
cp .env.example .env
jupyter notebook notebook/document.ipynb
jupyter notebook notebook/document_retrieval.ipynb
```

Run the ingestion notebook first to build the Chroma collection, then run the retrieval notebook to ask questions against it. A `GROQ_API_KEY` is required in `.env` for the retrieval step.

## Testing

There is no automated test suite; correctness is currently verified by inspecting the retrieved chunks and generated answers directly in the notebooks. Extracting the ingestion and retrieval logic into plain Python modules with `pytest` coverage over chunking and retrieval behavior is the natural next step.

## Deployment

The project currently runs as local notebooks against a persisted Chroma directory on disk. Wrapping the retrieval notebook's logic in a FastAPI endpoint, and moving the vector store to a managed or server-based deployment, would be the next step toward a deployable RAG service.

## Engineering Decisions

Ingestion and retrieval were deliberately split into separate notebooks so that the expensive step, embedding and persisting documents, only needs to run when the source documents actually change, while question answering can be iterated on quickly against the existing vector store. Returning `source_documents` from the `RetrievalQA` chain was a deliberate choice to keep answers auditable rather than treating the LLM's output as a black box.

## Status

The ingestion and retrieval notebooks both run end to end against a real Chroma store and a real Groq-backed LLM. The next meaningful step is turning the notebook logic into a reusable, testable Python package.
