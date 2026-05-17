import os
import time
import google.generativeai as genai
from dotenv import load_dotenv
from ingest import load_documents # Importing the function from Phase 1

# 1. Load the API Key and Configure Gemini
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: API Key not found. Please add it to your .env file.")
    exit()

genai.configure(api_key=api_key)

# We use the specific embedding model from Gemini
EMBEDDING_MODEL = "models/gemini-embedding-2"

def chunk_text(text, max_chars=1000, chunk_size=800, overlap=100):
    """
    Semantic chunking: Split by paragraphs (\n\n) first.
    If a paragraph is longer than max_chars, split it with overlapping chunks.
    """
    chunks = []
    paragraphs = text.split('\n\n')
    
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
            
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            # Fallback overlapping chunking for large paragraphs
            start = 0
            while start < len(p):
                end = start + chunk_size
                chunk = p[start:end]
                chunks.append(chunk)
                start += (chunk_size - overlap)
                
    return chunks

def generate_embeddings(documents):
    """
    Takes our loaded documents, chunks them, and gets the vector math from Gemini.
    """
    knowledge_base = []
    
    for doc in documents:
        print(f"\nProcessing document: {doc['source']}")
        
        # Chop the text into smaller pieces
        chunks = chunk_text(doc['text'])
        print(f" -> Split into {len(chunks)} chunks.")
        
        for i, chunk in enumerate(chunks):
            # To avoid Free-Tier limits (100 RPM) cleanly, wait briefly:
            # We use an exponential backoff loop in case we hit the 429 quota
            success = False
            retries = 0
            
            while not success and retries < 3:
                try:
                    # Delay slightly to maintain < 100 requests per minute
                    time.sleep(0.65)
                    
                    # Hit the Gemini API to get the vector representation
                    result = genai.embed_content(
                        model=EMBEDDING_MODEL,
                        content=chunk,
                        task_type="RETRIEVAL_DOCUMENT",
                        title=f"{doc['source']}_chunk_{i}"
                    )
                    
                    # Store the original text, the metadata, and the math (vector) together
                    knowledge_base.append({
                        "source": doc['source'],
                        "chunk_id": i,
                        "text": chunk,
                        "vector": result['embedding']
                    })
                    success = True
                    
                except Exception as e:
                    print(f"    [!] API Error/Rate Limit on chunk {i}: Sleeping for 30s... ({e})")
                    time.sleep(30)
                    retries += 1
            
            if not success:
                print(f"    [!] Failed to embed chunk {i} after multiple retries. Skipping.")
            
    return knowledge_base

if __name__ == "__main__":
    print("--- Starting Phase 2: Chunking & Embedding ---")
    
    # Load the dummy files using our Phase 1 script
    raw_docs = load_documents("./data")
    
    # Generate the embeddings
    vectorized_data = generate_embeddings(raw_docs)
    
    print(f"\nSuccess! Generated {len(vectorized_data)} total embedded chunks.")
    
    # Let's peek at what an actual vector looks like for the first chunk
    if vectorized_data:
        sample_vector = vectorized_data[0]['vector']
        print(f"\nSample Vector dimensions (length of the array): {len(sample_vector)}")
        print(f"First 5 numbers of the vector: {sample_vector[:5]}")