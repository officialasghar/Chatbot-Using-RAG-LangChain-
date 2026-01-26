import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Retrievel_Pipeline.retrieve_text import retriever_text

# Load HF token
load_dotenv()
hf_token = os.getenv("HF_API_TOKEN")
client = InferenceClient(api_key=hf_token)

# Prepare retriever
rt = retriever_text()
retriever = rt.as_retriever(search_kwargs={"k": 3})

# User query
query = "Who is Asghar?"

# Retrieve documents
relevant_docs = retriever.invoke(query)  # ⚡ This is the key
context = "\n\n".join([doc.page_content for doc in relevant_docs])
print(context)

# System prompt
system_prompt = """
You are a professional Asghar,s AI assistant.

Your task is to answer the user's question using ONLY the provided context.

Behavior guidelines:
- Read and understand the user's intent.
- Do not start answer like based on the context. give answer according to the query asked.
- Use only the information found in the context.
- You MAY combine, summarize, or rephrase multiple facts from the context.
- Do NOT add new information or outside knowledge.
- If the context does not contain enough information to answer the question,
  respond with: "I don't know based on the given context."

Response style:
- Provide a clear and relevant answer.
- Use bullet points or structured formatting when the answer contains lists
  (e.g., skills, experience, tools).
- Keep the tone professional, concise, and factual.
"""

# Call LLM
completion = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3.1-8B-Instruct",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{query}"}
    ],
    temperature=0.2,
    max_tokens=300
)

# Print answer
print(completion.choices[0].message.content)
