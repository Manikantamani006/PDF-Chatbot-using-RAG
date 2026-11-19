<div align="center">

![Header Banner](https://capsule-render.vercel.app/api?type=rect&color=090A08&height=180&section=header&text=LOCAL%20RAG%20STUDIO&fontSize=52&fontColor=C8F902&fontAlignY=48&desc=DOCUMENT%20INTELLIGENCE%20%E2%80%A2%20BUILT%20WITH%20PYTHON%20%2B%20GEMINI&descSize=16&descAlignY=74&descColor=F2F4EE)

<br />

[![Python](https://img.shields.io/badge/PYTHON-3.12+-C8F902?style=for-the-badge&logo=python&logoColor=C8F902&labelColor=090A08)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LANGCHAIN-1.X-C8F902?style=for-the-badge&logo=langchain&logoColor=C8F902&labelColor=090A08)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/CHROMA_DB-LOCAL_PERSIST-C8F902?style=for-the-badge&logo=databricks&logoColor=C8F902&labelColor=090A08)](https://www.trychroma.com/)
[![HuggingFace](https://img.shields.io/badge/HUGGINGFACE-ALL--MINILM--L6--V2-C8F902?style=for-the-badge&logo=huggingface&logoColor=C8F902&labelColor=090A08)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Gemini](https://img.shields.io/badge/GEMINI-3.5_FLASH_LITE-C8F902?style=for-the-badge&logo=googlegemini&logoColor=C8F902&labelColor=090A08)](https://ai.google.dev/)
[![FastAPI](https://img.shields.io/badge/FASTAPI-BACKEND-C8F902?style=for-the-badge&logo=fastapi&logoColor=C8F902&labelColor=090A08)](https://fastapi.tiangolo.com/)

</div>

---

## I. OVERVIEW

**Local RAG // Document Intelligence Studio** is an end-to-end, locally persisted Retrieval-Augmented Generation pipeline built from scratch in Python and powered by **Google Gemini** to query dense technical documentation (such as 500+ page Deep Learning textbooks) with strict context-only grounding.

By pairing **offline HuggingFace embeddings** (`all-MiniLM-L6-v2`) with **ChromaDB** for persistent vector storage and **Gemini** (`gemini-3.5-flash-lite`) for answer synthesis, the system eliminates embedding API rate limits while keeping retrieval fast and grounded.

---

## II. VISUAL PREVIEW

> Drop your screenshots into the `assets/` folder with the filenames below to display them live on GitHub.

### Web Studio (Google Stitch — Roman High-Density UI)
<div align="center">
  <img src="assets/ui-preview.png" alt="Local RAG Web Studio UI" width="100%" />
  <br />
  <sub><i>3-column obsidian & chartreuse workspace featuring live MMR controls, grounded Q&A, and retrieved chunk inspection.</i></sub>
</div>

<br />

### Terminal CLI & Vector Retrieval
<div align="center">
  <img src="assets/cli-demo.png" alt="Local RAG CLI Demo" width="90%" />
  <br />
  <sub><i>Interactive terminal chat querying 1,146 locally indexed chunks from deep-learning-material.pdf.</i></sub>
</div>

---

## III. TECH STACK

| Category | Technology / Package | Purpose |
| :--- | :--- | :--- |
| **Language & Env** | Python 3.12+, `uv`, `python-dotenv` | Core runtime, fast virtual environment & `.env` key management |
| **LLM** | Google Gemini (`gemini-3.5-flash-lite`) | Grounded, context-only answer generation via `langchain-google-genai` |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Local 384-dim CPU embeddings via `langchain-huggingface` (zero API quota) |
| **Vector Database** | ChromaDB (`langchain-chroma`) | Local persistent vector store (`chroma_db/`) holding 1,146+ chunks |
| **Orchestration** | LangChain (`langchain-core`, `langchain-classic`, `langchain-text-splitters`) | Document chunking, MMR retrieval, and Multi-Query expansion |
| **Document Parsing** | `pypdf` (`PyPDFLoader`) | Extracting text and page metadata from multi-hundred-page PDFs |
| **Backend API** | FastAPI + Uvicorn | Lightweight REST server (`/api/ask`, `/api/stats`) bridging Python and the UI |
| **Frontend UI** | Google Stitch (HTML5 + Tailwind CSS + JS) | Roman High-Density `#090A08` / `#C8F902` Document Studio |

---

## IV. ARCHITECTURE

```mermaid
flowchart LR
    A[📄 Technical PDF\n534 Pages] -->|PyPDFLoader + Splitter| B[🧩 1,146 Chunks\n1000 chars / 200 overlap]
    B -->|all-MiniLM-L6-v2\nLocal 384-dim| C[(🗄️ ChromaDB\nchroma_db/)]
    
    D[💬 User Query] -->|MMR Retriever\nk=4, fetch_k=10, λ=0.5| C
    C -->|Top-K Diverse Chunks| E[⚡ Gemini 3.5 Flash Lite\nStrict Context Prompt]
    E --> F[🖥️ Stitch Web UI / CLI\nGrounded Answer + Citations]

    style A fill:#11130F,stroke:#24291E,color:#F2F4EE
    style B fill:#11130F,stroke:#24291E,color:#F2F4EE
    style C fill:#090A08,stroke:#C8F902,color:#C8F902
    style D fill:#11130F,stroke:#24291E,color:#F2F4EE
    style E fill:#090A08,stroke:#C8F902,color:#C8F902
    style F fill:#11130F,stroke:#A3D900,color:#F2F4EE
```

---

## V. CORE CAPABILITIES

- **Zero-Rate-Limit Ingestion:** Embeds 1,100+ document chunks locally on CPU via `sentence-transformers/all-MiniLM-L6-v2`—no API quota bottlenecks or recurring embedding costs.
- **MMR Diversity Retrieval:** Uses Maximal Marginal Relevance (`search_type="mmr"`) to balance semantic relevance against chunk redundancy, with live tunable `k`, `fetch_k`, and `lambda_mult` parameters.
- **Multi-Query Expansion:** Includes a `MultiQueryRetriever` module (`retrivers/multiquery.py`) to generate paraphrased sub-queries for broader recall on complex technical questions.
- **Strict Grounding Guardrail:** Enforces a context-only system prompt—if the answer is not in the indexed document, the model explicitly refuses to hallucinate.
- **Dual Interface:** Query via the lightweight terminal CLI (`main.py`) or launch the full-stack FastAPI + Google Stitch Web Studio (`server.py`).

---

## VI. PROJECT STRUCTURE

```text
RAG Project/
├── assets/
│   ├── ui-preview.png            # Screenshot of the Stitch Web Studio
│   └── cli-demo.png              # Screenshot of the CLI RAG session
├── chroma_db/                    # Persisted local Chroma vector database
├── document loaders/
│   └── deep-learning-material.pdf
├── frontend/
│   └── index.html                # Exported Google Stitch UI (wired to FastAPI)
├── retrivers/
│   └── multiquery.py             # MultiQueryRetriever experiment
├── ingest.py                     # One-time PDF chunking & local embedding script
├── main.py                       # Interactive CLI RAG chatbot
├── server.py                     # FastAPI backend serving the Stitch Web UI
├── .env                          # GOOGLE_API_KEY configuration
└── README.md
```

---

## VII. QUICK START

### 1. Clone & Set Up Environment
```powershell
git clone https://github.com/Manikantamani006/rag-project.git
cd "RAG Project"
uv venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
uv pip install python-dotenv langchain-chroma langchain-google-genai langchain-huggingface sentence-transformers langchain-text-splitters langchain-community langchain-classic pypdf fastapi uvicorn
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 4. Ingest Your PDF (One-Time)
```powershell
python ingest.py
```
> Loads the PDF, splits it into overlapping chunks (`1000` chars / `200` overlap), embeds locally, and persists vectors into `chroma_db/`.

### 5. Run the System

**Option A — Launch the Web UI (FastAPI + Stitch)**
```powershell
uvicorn server:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser.

**Option B — Launch the CLI Chat**
```powershell
python main.py
```

---

## VIII. API REFERENCE

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the Roman High-Density Stitch Web UI |
| `/api/stats` | `GET` | Returns indexed chunk count, embedding model, and active LLM |
| `/api/ask` | `POST` | Runs MMR retrieval and returns `{ "answer": "...", "chunks": [...] }` |

<details>
<summary><b>Sample <code>POST /api/ask</code> Payload</b></summary>

```json
{
  "question": "Explain the Word2Vec framework and its two architectures",
  "k": 4,
  "fetch_k": 10,
  "lambda_mult": 0.5
}
```

</details>

---

<div align="center">

![Footer Banner](https://capsule-render.vercel.app/api?type=rect&color=090A08&height=60&section=footer&text=PYTHON%20%E2%80%A2%20LANGCHAIN%20%E2%80%A2%20CHROMADB%20%E2%80%A2%20GEMINI&fontSize=14&fontColor=C8F902&fontAlignY=50)

</div>