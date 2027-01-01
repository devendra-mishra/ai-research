from vllm import LLM, SamplingParams

SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.")
questions = [
    "How do I attach a block storage volume to a node in MyAccount?",
    "What is a model endpoint in TIR?",
]

llm = LLM(model="aideven/e2e-docs-qwen3-8b", max_model_len=8192)
params = SamplingParams(temperature=0, max_tokens=512)
outputs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in questions],
                   params)
for q, o in zip(questions, outputs):
    print(f"Q: {q}\nA: {o.outputs[0].text}\n")
