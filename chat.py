import os
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv

# 1. Setup API and Models
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Error: API Key not found.")
    exit()

genai.configure(api_key=api_key)
# Explicitly use valid models from our earlier tests
EMBEDDING_MODEL = "models/gemini-embedding-2"
GENERATION_MODEL = "gemini-2.5-flash"

# 2. Connect to Local Vector Database securely
try:
    client = chromadb.PersistentClient(path="./vector_db")
    collection = client.get_collection(name="chanakya_syllabus")
except Exception as e:
    print(f"Error connecting to the local database: {e}")
    print("Ensure you have run store.py to generate the embeddings first.")
    exit()

def search_knowledge_base(query, program_filter=None, top_k=10):
    """
    Converts the question to a vector, searches ChromaDB, and returns the best chunks.
    Increased top_k to 10 to guarantee diversity between PDF and txt sources.
    """
    try:
        # Embed the user's question
        query_vector = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=query,
            task_type="RETRIEVAL_QUERY"
        )['embedding']
        
        # Optional metadata filtering
        where_clause = {"program": program_filter} if program_filter else None

        # Search the database with higher top_k to get diverse results
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where_clause
        )
        
        # Extract the raw text documents from the results
        if results['documents'] and len(results['documents'][0]) > 0:
            # Sort by source to ensure diverse results (PDFs + txt files mixed)
            combined = list(zip(results['documents'][0], results['metadatas'][0]))
            
            # Prioritize diversity: get the top results but mix PDF and txt sources
            pdf_results = [item for item in combined if item[1]['source'].endswith('.pdf')]
            txt_results = [item for item in combined if item[1]['source'].endswith('.txt')]
            
            # Interleave PDF and txt results for diversity
            diverse_results = []
            for i in range(max(len(pdf_results), len(txt_results))):
                if i < len(pdf_results):
                    diverse_results.append(pdf_results[i])
                if i < len(txt_results):
                    diverse_results.append(txt_results[i])
            
            # Take top results (now more diverse)
            diverse_results = diverse_results[:top_k]
            
            if diverse_results:
                documents = [item[0] for item in diverse_results]
                metadatas = [item[1] for item in diverse_results]
                return documents, metadatas
            
        return [], []
    except Exception as e:
        print(f"Error during search: {e}")
        return [], []

def generate_answer(query, retrieved_chunks, retrieved_metadatas, chat_history):
    """
    Feeds the retrieved context, interaction history, and user's question to the main Gemini model.
    Returns the answer and a formatted sources string.
    """
    if not retrieved_chunks:
        return "I couldn't find any relevant information in the syllabus notes to answer that.", ""

    # Combine the retrieved chunks into a single text block securely
    context = "\n\n---\n\n".join(retrieved_chunks)
    
    # Isolate unique source files from metadata
    sources = set()
    for meta in retrieved_metadatas:
        if 'source' in meta:
            sources.add(meta['source'])
    sources_string = f"\n\n[Sources: {', '.join(sources)}]" if sources else ""
    
    # Format the conversational history
    history_text = "None"
    if chat_history:
        # Take the last 3 exchanges (6 items: 3 User, 3 Bot)
        history_text = "\n".join([f"{role}: {msg}" for role, msg in chat_history[-6:]])
    
    # Advanced RAG Prompt Architecture with Memory
    prompt = f"""
    You are the Chanakya University Super-Syllabus Bot, an expert academic assistant.
    Answer the user's question based strictly on the provided Context below. 
    If the answer is not contained in the Context, refuse gracefully by saying "I don't have enough information in the current syllabus to answer that." 
    Do not hallucinate or use outside knowledge. Answer in a helpful, strictly educational tone.

    PREVIOUS CONVERSATION HISTORY:
    {history_text}

    CONTEXT:
    {context}

    USER QUESTION:
    {query}
    """
    
    try:
        # Call the text generation model
        model = genai.GenerativeModel(GENERATION_MODEL)
        response = model.generate_content(prompt)
        return response.text, sources_string
    except Exception as e:
        return f"Error connecting to Generative Model: {e}", ""

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🎓 Chanakya Super-Syllabus Bot Initialized!")
    print("   Powered by Gemini 2.5 & ChromaDB")
    print("   Type 'exit' or 'quit' to close.")
    print("="*50 + "\n")
    
    chat_history = []
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye! Happy studying.")
                break
            
            if not user_input:
                continue

            filter_choice = input("Filter by program? (mca / msc / none): ").strip().lower()
            active_filter = filter_choice if filter_choice in ['mca', 'msc'] else None

            print("-> Searching relevant study notes...", end="\r")
            relevant_texts, relevant_metadatas = search_knowledge_base(user_input, program_filter=active_filter)
            print("-> Searching relevant study notes... Done.")
            
            print("-> Generating grounded answer...", end="\r")
            answer, sources_string = generate_answer(user_input, relevant_texts, relevant_metadatas, chat_history)
            print("-> Generating grounded answer... Done.      ")
            
            final_bot_response = answer + sources_string
            print(f"\nBot: {final_bot_response}")
            
            # Update conversational memory
            chat_history.append(("User", user_input))
            chat_history.append(("Bot", answer))
        
        except KeyboardInterrupt:
            print("\nGoodbye! Happy studying.")
            break
        except Exception as e:
            print(f"\nUnexpected error: {e}")
