import os

from src.loader import load_documents
from src.chunker import split_documents
from src.embeddings import get_embeddings
from src.vectordb import create_vector_db
from src.retriever import retrieve

from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM


PDF_PATH = "data/raw/Introductin_to_Data_Mining.pdf"
VECTOR_DB_DIR = "vector_store"


print("Loading documents...")
documents = load_documents(PDF_PATH)

print("Splitting documents...")
chunks = split_documents(documents)

print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

print("Creating embeddings...")
embeddings = get_embeddings()


# Load existing DB or create a new one
db_file = os.path.join(VECTOR_DB_DIR, "chroma.sqlite3")

if os.path.exists(db_file):

    print("Loading existing vector DB...")

    vectordb = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

else:

    print("Building vector DB...")
    vectordb = create_vector_db(chunks, embeddings)


print("Vector DB ready!")


# Initialize LLM
llm = OllamaLLM(model="qwen3:4b")


while True:

    query = input("\nAsk a question (or type 'exit'): ")

    if query.lower() == "exit":
        break

    docs = retrieve(query, vectordb)

    print("\n--- Retrieved Context ---")

    for doc in docs:
        print("\nPage:", doc.metadata.get("page"))
        print(doc.page_content[:300], "...")

    # Build context
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful assistant.

Use ONLY the context below to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    print("\n--- Answer ---\n")
    print(response)