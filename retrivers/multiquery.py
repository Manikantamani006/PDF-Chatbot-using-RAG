import logging
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

load_dotenv()

# Logs the generated sub-queries in your terminal so you can see MultiQuery in action
logging.basicConfig()
logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)

docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

# Reuse your working Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = Chroma.from_documents(docs, embeddings)

# Base retriever (fetching top 2 per generated sub-query)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

primary_llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
fallback_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    timeout=20,
    max_retries=2,
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

query = "What is gradient descent?"
retrieved_docs = multi_query_retriever.invoke(query)

print("\nRetrieved Unique Documents:\n")
for doc in retrieved_docs:
    print("-", doc.page_content)