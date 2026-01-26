from load_document import load_ducuments
from chunking import text_splitter
from doc_to_embeddings import embed_model
from vector_database import create_vector_db

def main():
    # Step_01
    #load pdf file from the path and upload it as documents
    path="/home/wise/Artificial_Intelligence/Embeddings/dataset"
    documents=load_ducuments(path)
    print("Step_01 Completed: ->> Data Loaded Successfully")

    # Step_02
    #take th uploaded documents and make its chunks.
    chunks=text_splitter(documents)
    print("Step_02 Completed: ->> Data converted into chunks Successfully")

    # Step_03
    #Give chunks and embedding model to Chroma which generate vector_db
    create_vector_db(chunks, embed_model)
    print("Step_03 Completed: ->> Vector_db created Successfully")



if __name__=="__main__":
    main()