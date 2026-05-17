import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
from ingest import load_documents
from embed import generate_embeddings

# Constants
DB_PATH = "./vector_db"
COLLECTION_NAME = "chanakya_syllabus"

def initialize_database(db_path: str = DB_PATH) -> chromadb.Collection:
    """
    Initializes and returns a persistent ChromaDB collection.
    By using 'get_or_create_collection', we ensure idempotency.
    """
    try:
        # Initialize the persistent client
        client = chromadb.PersistentClient(path=db_path)
        
        # Create or load the collection with cosine similarity
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Database initialized at: {os.path.abspath(db_path)}")
        return collection
    except Exception as e:
        print(f"Error initializing ChromaDB: {e}")
        raise

def store_embeddings(knowledge_base: List[Dict[str, Any]], collection: chromadb.Collection) -> None:
    """
    Prepares vectorized data and upserts it into the ChromaDB collection.
    Upsert is used to avoid duplicate errors if the script is run multiple times.
    """
    if not knowledge_base:
        print("Warning: Knowledge base is empty. Nothing to store.")
        return

    ids = []
    documents = []
    embeddings = []
    metadatas = []
    
    for item in knowledge_base:
        # Construct a precise ID mapping back to the chunk
        chunk_id = f"{item['source']}_chunk_{item['chunk_id']}"
        ids.append(chunk_id)
        
        documents.append(item['text'])
        embeddings.append(item['vector'])
        
        # Determine the program logically for metadata filtering
        source_lower = item['source'].lower()
        if "mca" in source_lower:
            program_type = "mca"
        elif "msc" in source_lower:
            program_type = "msc"
        else:
            program_type = "general"

        metadatas.append({
            "source": item['source'],
            "program": program_type,
            "chunk_id": item['chunk_id']
        })
        
    print(f"Upserting {len(ids)} chunks to the Vector Database collection '{collection.name}'...")
    
    try:
        # Upsert: update existing items or insert new ones
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print("Successfully saved items to the local database.")
    except Exception as e:
        print(f"Error saving to database: {e}")

if __name__ == "__main__":
    print("--- Starting Phase 3: Enhanced Local Storage ---")
    
    # 1. Load raw text
    try:
        raw_docs = load_documents("./data")
        if not raw_docs:
             print("No documents found to process. Exiting.")
             exit(0)
             
        # 2. Convert to vectors
        vectorized_data = generate_embeddings(raw_docs)
        
        # 3. Initialize the database
        syllabus_collection = initialize_database()
        
        # 4. Store the vectors using Upsert
        store_embeddings(vectorized_data, syllabus_collection)
        
        # 5. Verify it worked
        print(f"\nVerification: The '{COLLECTION_NAME}' collection currently holds {syllabus_collection.count()} chunks.")
    except Exception as e:
        print(f"An error occurred during Phase 3: {e}")
