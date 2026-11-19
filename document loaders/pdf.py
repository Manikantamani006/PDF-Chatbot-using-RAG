from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader

DIR_PATH = Path(__file__).resolve().parent / "document loaders"

# Loads all .txt files matching the glob pattern
loader = DirectoryLoader(
    str(DIR_PATH),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

docs = loader.load()
print(f"Total files ingested: {len(docs)}")