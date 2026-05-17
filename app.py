import streamlit as st
from chat import search_knowledge_base, generate_answer

# Initialize page configuration
st.set_page_config(page_title="Chanakya Super-Syllabus Bot", page_icon="🎓")

st.title("🎓 Chanakya Super-Syllabus Bot")

# Sidebar for Program Filter
st.sidebar.header("Settings")
filter_option = st.sidebar.radio(
    "Select Program Filter:",
    ("All", "MCA", "MSc Data Science")
)

# Convert UI selection to backend filter format
program_filter = None
if filter_option == "MCA":
    program_filter = "mca"
elif filter_option == "MSc Data Science":
    program_filter = "msc"

# Initialize Chat History in Session State
# `messages` is used for the Streamlit UI, `backend_history` is used for our custom generate_answer logic
if "messages" not in st.session_state:
    st.session_state.messages = []
if "backend_history" not in st.session_state:
    st.session_state.backend_history = []

# Display chat messages from history on app rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# React to user input
if prompt := st.chat_input("Ask a question about your syllabus..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        with st.spinner("Searching syllabus notes and generating answer..."):
            # 1. Retrieve the relevant context from ChromaDB with increased top_k for PDF diversity
            relevant_texts, relevant_metadatas = search_knowledge_base(prompt, program_filter=program_filter, top_k=10)
            
            # 2. Pass context and history to Gemini via backend
            answer, sources_string = generate_answer(
                query=prompt, 
                retrieved_chunks=relevant_texts, 
                retrieved_metadatas=relevant_metadatas, 
                chat_history=st.session_state.backend_history
            )
            
            # Combine the final response string
            full_response = answer + sources_string
            
            st.markdown(full_response)
            
    # Add assistant response to UI chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    
    # Update backend history for contextual memory (using the exact tuple format expected)
    st.session_state.backend_history.append(("User", prompt))
    st.session_state.backend_history.append(("Bot", answer))
