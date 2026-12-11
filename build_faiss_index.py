"""
Step 1 of RAG: Load PDFs -> Chunk text -> Create embeddings -> Save FAISS index
Run this ONCE (and again any time you add or change a file in rag_files/):
    python build_faiss_index.py
"""
#pip install langchain langchain-community langchain-text-splitters langchain-openai openai faiss-cpu pypdf
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# --- Config ---
PDF_FOLDER = "rag_files"
FAISS_INDEX_PATH = "faiss_index"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")  # set this in your .env file

# --- Step 1: Load PDFs ---
# put the resume, course descriptions, STAR guide and job descriptions in rag_files/
print("Loading PDFs...")
documents = []
for filename in os.listdir(PDF_FOLDER):
    if filename.endswith(".pdf"):
        filepath = os.path.join(PDF_FOLDER, filename)
        loader = PyPDFLoader(filepath)
        docs = loader.load()
        documents.extend(docs)
        print(f"  Loaded: {filename} ({len(docs)} pages)")

print(f"Total pages loaded: {len(documents)}")

# --- Step 2: Split into chunks ---
print("\nSplitting into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    # 500 characters = ~125 tokens = 80-100 words. Bigger than the class example (150)
    # because 150 characters is about one sentence, which split course descriptions and
    # resume jobs into pieces that made no sense alone. 500 keeps one course description,
    # one resume job, or one STAR step together in a single chunk.
    chunk_size=500,
    # 50 characters (~10%) of overlap so a sentence cut at the edge of one chunk
    # also appears at the start of the next one and no idea is lost
    chunk_overlap=50,
)
chunks = text_splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")

# Print all chunks
# This is here so we can see what happened with the documents
for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(f"Source: {chunk.metadata['source']}, Page: {chunk.metadata['page']}")
    print(chunk.page_content)

# --- Step 3: Create embeddings and build FAISS index ---
print("\nCreating embeddings and building FAISS index...")
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
vectorstore = FAISS.from_documents(chunks, embeddings)

# --- Step 4: Save the faiss file ---
vectorstore.save_local(FAISS_INDEX_PATH)
print(f"\nDone! FAISS index saved to: '{FAISS_INDEX_PATH}/'")
