# DocuQuery AI - PDF Chatbot using RAG

DocuQuery AI is a premium, highly interactive Retrieval-Augmented Generation (RAG) PDF Chatbot built using Python, LangChain, FAISS, Streamlit, and Google's Gemini models. It allows users to upload any PDF document, automatically indexes its content using vector embeddings, and enables real-time conversational querying.

---

## ⚡ Features

- **Interactive ChatGPT-Like Interface**: A seamless conversational UI powered by Streamlit's native chat elements (`st.chat_message` and `st.chat_input`).
- **High-Performance Vector Search**: Leverages FAISS (Facebook AI Similarity Search) to perform fast semantic lookups.
- **Optimized Caching**: Processes and indexes documents once per upload via Streamlit's resource caching, resulting in instant response times for subsequent queries.
- **Document Insights Sidebar**: Offers real-time metrics showing the document name, total page count, and total split text chunks.
- **Beautiful Dark-Theme Styling**: Premium look and feel designed with custom glassmorphic styling, HSL colors, and Outfit/Inter fonts.

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Orchestration**: LangChain & LangChain Community
- **LLM Model**: ChatGoogleGenerativeAI (`gemini-2.5-flash`)
- **Embedding Model**: GoogleGenerativeAIEmbeddings (`models/gemini-embedding-001`)
- **Vector Database**: FAISS (CPU-based)
- **PDF Processing**: PyPDF

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python (version 3.9+) installed on your machine.

### Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/dharshanick/pdf-chatbot-rag-langchain.git
   cd pdf-chatbot-rag-langchain
   ```

2. Install dependencies:
   ```bash
   pip install langchain langchain-community langchain-text-splitters pypdf faiss-cpu streamlit python-dotenv langchain-google-genai
   ```

3. Configure Environment Variables:
   Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=YOUR_GEMINI_API_KEY_HERE
   ```

---

## 🏃 Running the Application

To start the Streamlit chat application, run the following command:

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser, upload your PDF document, and start chatting!

---

## 📁 Repository Structure

```
PDF_Chatbot/
│
├── streamlit_app.py   # Main Streamlit Chat Interface
├── app.py             # CLI version of the RAG pipeline
├── sample.pdf         # Default sample PDF (Bitcoin Whitepaper)
├── .gitignore         # Excludes build artifacts, virtual envs, and keys
├── .env.example       # Template for environment variables
└── README.md          # Project Documentation
```

---

## 🛡️ License

This project is licensed under the MIT License.
