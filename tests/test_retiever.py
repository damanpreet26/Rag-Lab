from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# load existing vector database
db = Chroma(
    persist_directory="./vector_db",
    embedding_function=embeddings
)

print("Document count:", db._collection.count())

# create retriever
retriever = db.as_retriever(search_kwargs={"k": 2})

query = input("Query: ")

docs = retriever.invoke(query)

print("\nRetrieved documents:\n")

for d in docs:
    print(d.page_content)
    print("-" * 40)