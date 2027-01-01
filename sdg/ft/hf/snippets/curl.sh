curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "e2e-docs-qwen3-8b",
    "temperature": 0,
    "max_tokens": 512,
    "messages": [
      {"role": "system", "content": "You are the E2E Cloud documentation assistant. Answer questions about E2E Networks'"'"' MyAccount and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, bold for UI labels and backticks for parameters, values and endpoints."},
      {"role": "user", "content": "How do I create a project in MyAccount?"}
    ]
  }' | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
