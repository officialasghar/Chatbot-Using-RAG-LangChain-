from langchain_chroma import Chroma

def create_vector_db(chunks, embed_model):
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embed_model,
        collection_name="Quaid_and_Iqbal",
        persist_directory=("db/chroma_db"),
        collection_metadata={"hnsw:space": "cosine"}
    )

    return vector_store

  
