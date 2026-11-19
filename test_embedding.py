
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