import warnings
warnings.filterwarnings("ignore")

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Target URL (Official Apple MacBook Pro Specifications)
URL = "https://www.apple.com/in/macbook-pro/liquid-retina-xdr-display/specs/"

# 2. Scrape and load page documents
# Note: Provide a standard User-Agent so modern web servers don't block the request
loader = WebBaseLoader(
    web_paths=(URL,),
    header_template={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
)

docs = loader.load()

# Optional: Clean up whitespace noise common in HTML dumps
cleaned_text = " ".join(docs[0].page_content.split())

# 3. Define Prompt Template
template = ChatPromptTemplate.from_messages([
    ("system", "You are an AI analyst. Answer questions strictly based on the provided web content."),
    ("human", "Web Content:\n{data}\n\nQuestion: {question}")
])

# 4. Model with retries for transient 503 errors
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    max_retries=5
)

# 5. Build LCEL Chain
chain = template | model | StrOutputParser()

# 6. Execute Query
question = "What are the core hardware specs (chip, CPU/GPU, display, battery) mentioned for the new MacBook Pro?"
answer = chain.invoke({
    "data": cleaned_text[:12000],  # Pass parsed content slice
    "question": question
})

print("Source URL:", docs[0].metadata.get("source"))
print("Title:", docs[0].metadata.get("title"))
print("\n--- Model Response ---\n")
print(answer)
