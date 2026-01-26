from langchain_text_splitters import RecursiveCharacterTextSplitter
from load_document import load_ducuments

def text_splitter(documents, chunk_size=500, chunk_overlap=0):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks=splitter.split_documents(documents)
    return chunks


if __name__=="__main__":
    path="/home/wise/Artificial_Intelligence/Embeddings/dataset"
    documents=load_ducuments(path)

    chunks=text_splitter(documents)

    for i, chunk in enumerate(chunks):
        # print("Chunking Result:")
        # print(f"Chunk {i+1}:")
        # print(chunk.page_content)
        # print(chunk.metadata)
        # print(len(chunk.page_content))
        # print("-" * 80)
        print(i, len(chunk.page_content))
        print(i,"  >> Text:  ", chunk)