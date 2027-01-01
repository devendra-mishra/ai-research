from openai import OpenAI

SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.")

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

stream = client.chat.completions.create(
    model="e2e-docs-qwen3-8b",
    messages=[{"role": "system", "content": SYSTEM},
              {"role": "user", "content": "How do I launch a notebook in TIR?"}],
    temperature=0,
    max_tokens=512,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
