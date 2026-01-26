# from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()
hf_token = os.getenv("HF_API_TOKEN")

def get_embeddings():
    return HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        task="feature-extraction",
        huggingfacehub_api_token=hf_token,
    )

embed_model = get_embeddings()

if __name__=="__main__":
    chunk_texts = ["This is a sample chunk of text for embedding."
                   "Here is another chunk to test the embedding model."]
    vectors=embed_model.embed_documents(chunk_texts)
    print(len(vectors[0]))
