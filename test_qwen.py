import ollama

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "What is a tender document in one sentence?"
        }
    ]
)

print("\nQWEN RESPONSE:")
print(response.message.content)