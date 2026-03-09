import os
import shutil

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

docs = [
    Document(page_content="demon is my name and funnily everyone calls me raman"),
    Document(page_content="my name is damanpreet"),
    Document(page_content="hello hero you are strongs"),
    Document(page_content="hero is a person who has super powers and saves the world")
    
]


# Delete existing vector DB if it exists
persist_directory = "./vector_db"
if os.path.exists(persist_directory):
    shutil.rmtree(persist_directory)

# create vector DB
db = Chroma.from_documents(
    docs,
    embedding=embeddings,
    persist_directory=persist_directory,
    # collection_name="test"
)

query = "batman is here"
results = db.similarity_search_with_score(query, k=2)

print("\nResults:\n")

for doc, score in results:
    similarity = 1 - score
    print("Document:", doc.page_content)
    print("Distance:", score)
    print("Similarity:", similarity)
    print("-" * 40)