import chromadb
from chromadb.config import Settings

# Path to your ChromaDB
db_path = "/home/wise/Artificial_Intelligence/Embeddings/db/chroma_db"

# Initialize ChromaDB client
client = chromadb.PersistentClient(path=db_path)

# List all collections
collections = client.list_collections()
print(f"Found {len(collections)} collection(s):\n")

for collection in collections:
    print(f"Collection name: {collection.name}")
    print(f"Collection count: {collection.count()}")
    print("-" * 50)
    
    # Get the first entry from this collection
    if collection.count() > 0:
        result = collection.get(
            limit=1,
            include=['documents', 'metadatas', 'embeddings']
        )
        
        print("\n=== FIRST ENTRY ===\n")
        
        # Document (chunk)
        if result['documents']:
            print("📄 DOCUMENT/CHUNK:")
            print(result['documents'][0])
            print("\n" + "-" * 50 + "\n")
        
        # Metadata
        if result['metadatas']:
            print("🏷️  METADATA:")
            for key, value in result['metadatas'][0].items():
                print(f"  {key}: {value}")
            print("\n" + "-" * 50 + "\n")
        
        # Vector embedding
        if result['embeddings'] is not None and len(result['embeddings']) > 0:
            embedding = result['embeddings'][0]
            print("🔢 VECTOR EMBEDDING:")
            print(f"  Dimension: {len(embedding)}")
            print(f"  First 10 values: {embedding[:10]}")
            print(f"  Last 10 values: {embedding[-10:]}")
            print(f"\n  Full vector: {embedding}")
        
        # ID
        if result['ids'] and len(result['ids']) > 0:
            print(f"\n🆔 ID: {result['ids'][0]}")
    else:
        print("Collection is empty!")
    
    print("\n" + "=" * 50 + "\n")