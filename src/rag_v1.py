from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# load vector database
db = Chroma(
    persist_directory="./vector_db",
    embedding_function=embeddings
)

# retriever
retriever = db.as_retriever(search_kwargs={"k": 2})

# LLM
llm = OllamaLLM(model="qwen2.5:7b")

# prompt template
prompt_template = ChatPromptTemplate.from_template(
"""
You are a helpful assistant.

Answer the question using ONLY the context below and mention the source.

Context:
{context}

Question:
{question}

If the answer is not in the context, say "I don't know".
"""
)

query = input("Question: ")

# retrieve documents
docs = retriever.invoke(query)

print("\nRetrieved Context:\n")

context = ""
for d in docs:
    print("-", d.page_content)
    context += d.page_content + "\n"

# format prompt
prompt = prompt_template.format(
    context=context,
    question=query
)

# generate answer
response = llm.invoke(prompt)

print("\nAnswer:\n")
print(response)