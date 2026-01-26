from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader

def load_ducuments(doc_path):

    loader = DirectoryLoader(
        path=doc_path,
        glob="*.txt",
        loader_cls=TextLoader
        )
    
    documents = loader.load()

    return documents

if __name__=="__main__":

    path="/home/wise/Artificial_Intelligence/Embeddings/dataset"
    documents=load_ducuments(path)


    for i in range(len(documents)):
        print(f"Document {i+1}")


    # print("Document 01 Content: ", documents[0].page_content)
    print("Documents", documents[i])
