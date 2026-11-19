import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter



# Resolves relative to test.py regardless of where you execute the shell
FILE_PATH = Path(__file__).resolve().parent / "notes.txt"

loader = TextLoader(str(FILE_PATH), encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10,
)

chunks = splitter.split_documents(docs)

for i in chunks:
    print(i.page_content,"\n\n\n")