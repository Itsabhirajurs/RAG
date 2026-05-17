import os
import pdfplumber
from dotenv import load_dotenv

# Load the API key from the .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: API Key not found. Check your .env file.")
    exit()

def load_documents(directory_path):
    """Manually loads text and pdf files from a directory."""
    documents = []
    
    # Iterate through all files in the data folder
    for filename in os.listdir(directory_path):
        filepath = os.path.join(directory_path, filename)
        
        if filename.endswith(".txt"):
            with open(filepath, 'r', encoding='utf-8') as file:
                content = file.read()
                documents.append({
                    "source": filename,
                    "text": content
                })
                print(f"Successfully loaded: {filename}")
                
        elif filename.endswith(".pdf"):
            try:
                with pdfplumber.open(filepath) as pdf:
                    text_pages = []
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text_pages.append(page_text)
                    
                    content = "\n\n".join(text_pages)
                    if content.strip():
                        documents.append({
                            "source": filename,
                            "text": content
                        })
                        print(f"Successfully loaded: {filename}")
                    else:
                        print(f"Warning: No text extracted from {filename}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                
    return documents

# Test the function
if __name__ == "__main__":
    print("Starting Ingestion Phase...")
    my_syllabus_data = load_documents("./data")
    print(f"Total documents loaded: {len(my_syllabus_data)}")
