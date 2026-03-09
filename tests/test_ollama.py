import ollama

response = ollama.chat(
    model="phi3",
    messages=[{"role": "user", "content": "Explain transformers briefly"}]
)

print(response["message"]["content"])