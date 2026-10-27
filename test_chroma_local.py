from src.vector_store.chroma_store import get_chroma_collection

collection = get_chroma_collection()

print("Local ChromaDB connected successfully!")
print("Collection:", collection.name)
print("Existing records:", collection.count())