from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import sys

# Add parent directory to sys.path so we can import retriever
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Retrievel_Pipeline.retrieve_text import retriever_text

# Load environment variables
load_dotenv()
hf_token = os.getenv("HF_API_TOKEN")

if not hf_token:
    raise ValueError("HF_API_TOKEN not set in .env")

# Initialize HuggingFace Inference client
client = InferenceClient(api_key=hf_token)

# Initialize retriever
rt = retriever_text()
retriever = rt.as_retriever(search_kwargs={"k": 3})

# Initialize FastAPI
app = FastAPI(title="RAG Chatbot API")

# Request model
class QueryRequest(BaseModel):
    query: str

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

# API endpoint
@app.post("/ask")
def ask_question(request: QueryRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    # ------------------------------
    # Step 1: Retrieve relevant documents
    # ------------------------------
    relevant_docs = retriever.invoke(query)
    if not relevant_docs:
        return {
            "query": query,
            "answer": "I have no answer. Please Contact 03264963700 for further info."
        }

    # Step 2: Build context from retrieved docs
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # ------------------------------
    # Step 3: Call LLM to generate answer
    # ------------------------------
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{query}"}
        ]

        completion = client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            messages=messages,
            temperature=0.2,
            max_tokens=300
        )

        answer = completion.choices[0].message.content.strip()

    except Exception as e:
        # Catch errors from HuggingFace client
        answer = f"I have no answer. Error: {str(e)}"

    # Step 4: Return structured JSON
    return {"answer": answer}




# uvicorn main:app --reload --host 0.0.0.0 --port 8004



# stop service :      sudo systemctl stop rag-chatbot.service
#start service :      sudo systemctl restart rag-chatbot.service
   