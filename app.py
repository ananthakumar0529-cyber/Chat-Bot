import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print(f"Pages Loaded: {len(documents)}")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = text_splitter.split_documents(documents)

print(f"Chunks Created: {len(docs)}")

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

print("Embeddings Model Loaded!")

# Create FAISS Vector Database
vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

print("Vector Database Created!")

# Create Retriever
retriever = vectorstore.as_retriever()

print("Retriever Ready!")

# Ask Questions to the PDF
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

query = "What is blockchain?"

results = retriever.invoke(query)

context = "\n".join(
    [doc.page_content for doc in results]
)

prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}
"""

response = llm.invoke(prompt)

print(response.content)
