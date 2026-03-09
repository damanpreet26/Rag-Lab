# RAG Lab

RAG Lab is a hands-on project for building a **local Retrieval-Augmented Generation (RAG) system** from scratch using open-source tools.

The goal is to understand how modern AI systems work internally by implementing each component step-by-step: embeddings, vector databases, retrieval, prompt construction, and LLM generation.

Everything in this project runs **locally on a personal machine** without relying on paid cloud APIs.

---

# Architecture

The current system follows a standard RAG pipeline:

User Query
↓
Retriever
↓
Vector Database (Chroma)
↓
Relevant Document Chunks
↓
Prompt Template
↓
LLM (Qwen / Phi3 via Ollama)
↓
Generated Answer

Only the retrieved context is sent to the model, which helps reduce hallucinations and allows the model to answer questions using external knowledge.

---

# Tech Stack

**LLM Runtime**

* Ollama

**Models**

* Qwen2.5-7B
* Phi-3 Mini
* nomic-embed-text (embeddings)

**Frameworks**

* LangChain

**Vector Database**

* ChromaDB

**Language**

* Python

---

# Current Features

* Local embedding generation
* Vector similarity search
* Chroma vector database integration
* Retriever abstraction
* Prompt templating
* End-to-end RAG pipeline
* Fully local inference (no external API)

---

# Project Structure

```
rag-lab
│
├── rag
│   └── rag_v1.py
│
├── tests
│   ├── test_vectordb.py
│   └── test_retriever.py
│
├── vector_db
│
├── docs
│
├── requirements.txt
└── README.md
```

---

# Setup

### Clone the repository

```
git clone https://github.com/<username>/rag-lab.git
cd rag-lab
```

### Create virtual environment

```
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```
pip install langchain
pip install langchain-chroma
pip install langchain-ollama
pip install chromadb
```

---

# Install Models with Ollama

Install the required models locally:

```
ollama pull qwen2.5:7b
ollama pull phi3
ollama pull nomic-embed-text
```

Verify installation:

```
ollama list
```

---

# Run the RAG Pipeline

```
python rag/rag_v1.py
```

Example query:

```
Question: who is daman
```

The system will:

1. Retrieve relevant documents
2. Construct a prompt using retrieved context
3. Generate an answer using the local LLM

---

# Learning Goals

This project focuses on understanding:

* How embeddings work
* Vector similarity search
* Retrieval systems
* Prompt engineering
* RAG system design
* Local AI deployment

---

# Planned Improvements

Future iterations will include:

* Document ingestion pipeline
* Document chunking
* Metadata support
* Hybrid retrieval (BM25 + vector search)
* Reranking models
* Evaluation framework
* Performance optimization
* Lightweight UI interface

---

# License

MIT License
