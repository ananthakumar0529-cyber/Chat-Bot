import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS

load_dotenv()

# Set up page configurations
st.set_page_config(
    page_title="DocuQuery - Premium PDF AI Chat",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Global Styling */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Premium Gradient Header */
    .gradient-text {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    .subtitle-text {
        color: #a1a1aa;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphism containers */
    div[data-testid="stSidebar"] {
        background-color: rgba(17, 20, 28, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Sidebar styling enhancements */
    .sidebar-header {
        font-weight: 600;
        color: #ffffff;
        font-size: 1.3rem;
        margin-bottom: 1rem;
    }
    
    .stat-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .stat-label {
        font-size: 0.8rem;
        color: #8b8f9e;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stat-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #00f2fe;
    }
    
    /* Chat Message Design */
    .stChatMessage {
        border-radius: 16px !important;
        padding: 15px 20px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05) !important;
    }
    
    /* Custom spacing and button highlights */
    div.stButton > button {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.2) !important;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.3) !important;
    }
    
    </style>
""", unsafe_allow_html=True)

# Application Header
st.markdown('<div class="gradient-text">DocuQuery AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Chat with any PDF document powered by Gemini 2.5 Flash & FAISS vector search</div>', unsafe_allow_html=True)

# Sidebar Setup
with st.sidebar:
    st.markdown('<div class="sidebar-header">Upload Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a PDF file to analyze",
        type="pdf",
        help="Upload any PDF to parse and start talking to it"
    )

# Vector Store caching
@st.cache_resource(show_spinner="Analyzing and indexing PDF document...")
def process_pdf(uploaded_file):
    # Save the file temporarily
    temp_filename = "temp_uploaded.pdf"
    with open(temp_filename, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    # Load and process the document
    loader = PyPDFLoader(temp_filename)
    documents = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(documents)
    
    # Create VectorDB
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever()
    
    # Cleanup temp file
    try:
        os.remove(temp_filename)
    except Exception:
        pass
        
    return retriever, len(documents), len(docs)

# Initialize Session States
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# Main Workflow
if uploaded_file:
    # If the user uploaded a new file, clear the chat history
    if st.session_state.current_file != uploaded_file.name:
        st.session_state.messages = []
        st.session_state.current_file = uploaded_file.name
        
    # Process PDF and get retriever
    retriever, num_pages, num_chunks = process_pdf(uploaded_file)
    
    # Show statistics in the sidebar
    with st.sidebar:
        st.markdown("---")
        st.markdown('<div class="sidebar-header">Document Insights</div>', unsafe_allow_html=True)
        
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">File Name</div>
                <div style="font-weight: 600; color: white; margin-top: 5px; font-size: 0.95rem; word-break: break-all;">
                    {uploaded_file.name}
                </div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Total Pages</div>
                <div class="stat-value">{num_pages}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Text Chunks</div>
                <div class="stat-value">{num_chunks}</div>
            </div>
        """, unsafe_allow_html=True)
        
        # Clear chat button
        if st.button("🧹 Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    # Display existing chat messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Chat Input Box
    if question := st.chat_input("Ask a question about your PDF..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
            
        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Analyzing document context..."):
                try:
                    # Retrieve relevant content
                    results = retriever.invoke(question)
                    context = "\n\n".join([doc.page_content for doc in results])
                    
                    # Setup LLM model
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-2.5-flash",
                        temperature=0
                    )
                    
                    prompt = f"""
                    You are a helpful and precise assistant designed to answer questions about the uploaded document.
                    Answer the user's question using ONLY the provided context. If the answer is not in the context, say "I cannot find the answer in the document."
                    
                    Context:
                    {context}
                    
                    Question:
                    {question}
                    """
                    
                    response = llm.invoke(prompt)
                    st.markdown(response.content)
                    
                    # Save assistant response
                    st.session_state.messages.append({"role": "assistant", "content": response.content})
                except Exception as e:
                    st.error(f"Error fetching response: {e}")
else:
    # Landing Page styling
    st.info("👈 Please upload a PDF file in the sidebar to start querying your document!")
    
    # Display some guidelines/features
    st.markdown("""
        ### Features of DocuQuery AI:
        - **⚡ Fast Retrieval:** FAISS Vector Search matches your question to the relevant page content instantly.
        - **🧠 Advanced Understanding:** Gemini 2.5 Flash models synthesize information and format output cleanly.
        - **🔒 Secure Processing:** The PDF is chunked and embedded in-memory to guarantee quick processing.
    """)
