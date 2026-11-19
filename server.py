import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

app = FastAPI()

# 1. Load your existing local embeddings + persisted Chroma store
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"local_files_only": True},
)

vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model,
)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = StrOutputParser()

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context, say: "I could not find the answer in the document."
""",
    ),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])

# Request schema matching your Stitch UI controls
class QueryRequest(BaseModel):
    question: str
    k: int = 4
    fetch_k: int = 10
    lambda_mult: float = 0.5

@app.get("/")
def serve_ui():
    return FileResponse("frontend/index.html")

@app.get("/api/stats")
def get_stats():
    return {
        "total_chunks": vector_store._collection.count(),
        "embedding_model": "all-MiniLM-L6-v2",
        "llm_model": "gemini-3.5-flash-lite",
    }

@app.post("/api/ask")
def ask_rag(req: QueryRequest):
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": req.k,
            "fetch_k": req.fetch_k,
            "lambda_mult": req.lambda_mult,
        },
    )

    retrieved_docs = retriever.invoke(req.question)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    final_prompt = prompt.invoke({"context": context, "question": req.question})
    answer = parser.invoke(llm.invoke(final_prompt))

    chunks_payload = [
        {
            "rank": i + 1,
            "page": doc.metadata.get("page", 0) + 1,
            "source": doc.metadata.get("source", "deep-learning-material.pdf"),
            "text": doc.page_content,
        }
        for i, doc in enumerate(retrieved_docs)
    ]

    return {"answer": answer, "chunks": chunks_payload}