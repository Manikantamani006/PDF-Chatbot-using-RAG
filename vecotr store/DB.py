
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

import warnings
warnings.filterwarnings("ignore")

load_dotenv()

# 1. Define documents
docs = [
    Document(
        page_content="Python is widely used in Artificial Intelligence.",
        metadata={"source": "AI_book"}
    ),
    Document(
        page_content="Pandas is used for data analysis in Python.",
        metadata={"source": "DataScience_book"}
    ),
    Document(
        page_content="Neural networks are used in deep learning.",
        metadata={"source": "DL_book"}
    ),
]

# 2. Initialize embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 3. Create Chroma vector database
vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="./chroma-db"
)

print("Documents successfully embedded and stored!")

# 4. Test similarity search
results = vector_store.similarity_search(
    "What is used for data analysis?",
    k=2
)
for r in results:
    print(r)