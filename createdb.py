
# Load PDF
# Split the data into chunks
# Create embeddings
# Store into Chroma DB
import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

# 1. Load PDF
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "document loaders" / "deep-learning-material.pdf"

loader = PyPDFLoader(str(PDF_PATH))
documents = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=300,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = splitter.split_documents(documents)

print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

chunks = splitter.split_documents(documents)

# 3. Create embeddings
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

import time

vectorstore = Chroma(
    collection_name="attention_pdf",
    embedding_function=embedding_model,
    persist_directory="./chroma_db_gemini2"
)

batch_size = 10

for i in range(0, len(chunks), batch_size):

    batch = chunks[i:i + batch_size]

    vectorstore.add_documents(batch)

    print(f"Stored {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

    time.sleep(10)

print("Successfully stored all chunks!")


print(f"Successfully stored {len(chunks)} chunks in Chroma DB!")
