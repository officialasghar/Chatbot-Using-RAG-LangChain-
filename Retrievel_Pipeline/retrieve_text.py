import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Ingestion_pipeline.doc_to_embeddings import embed_model
from langchain_chroma import Chroma

def retriever_text():
    return Chroma(
            collection_name="Quaid_and_Iqbal", 
            persist_directory="db/chroma_db",
            embedding_function=embed_model,
            collection_metadata={"hnsw:space": "cosine"}
            )

# # retriever_text=retriever_text()

# if __name__=="__main__":

#     query = "who is asghar"
#     retriever = retriever_text.as_retriever(search_kwargs={"k": 3})

#     relevant_docs = retriever.invoke(query)
#     for i, doc in enumerate(relevant_docs):
#         print(f"Document {i+1}:")
#         print(doc.page_content)
#         print(doc.metadata)
#         print("-" * 80)