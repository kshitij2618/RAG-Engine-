 # Minimalist RAG Engine

A high-performance, local Retrieval-Augmented Generation (RAG) pipeline designed to ingest PDF documents, parse them into semantic vectors, and handle real-time contextual chat using the Groq API. This project features a completely decoupled architecture, separating a robust FastAPI backend from a custom, high-contrast monochrome Streamlit user interface.

## System Architecture

The application is split into two independent services that communicate via standard HTTP REST payloads:

* **Frontend Layer (`Streamlit`)**: A clean, text-heavy, pure black-and-white interface optimized for rapid developer interaction. It avoids bloated UI templates to focus strictly on prompt-and-response layout efficiency.
* **Backend Layer (`FastAPI`)**: Orchestrates the document ingestion pipeline, computes semantic text chunks, builds and hosts the local FAISS vector matrices, and manages secure upstream completion requests with Groq.

---

## Directory Structure

```text
rag_prj/
│
├── backend/
│   ├── __init__.py
│   └── rag_pipeline.py     # Document loaders, FAISS manager, and ChatGroq chains
│
├── data/
│   └── uploaded/           # Local filesystem storage for ingested raw PDFs
│
├── embeddings/             # Local binary cache folders for generated FAISS indexes
│
├── frontend/
│   └── chat_ui.py          # Custom monochrome Streamlit interface configuration
│
├── .env                    # System environment variables (API Keys)
├── .gitignore              # Git tracking exclusion configuration
├── main.py                 # FastAPI application root and endpoint routes
├── README.md               # Project documentation
└── requirements.txt        #libraries configuration
```
---
# NOTE: !!!
### create your own data/ uploaded and embeddings folder or this code would not work```

## Technical Stack

* **User Interface:** Streamlit (Custom HTML/CSS Injection)
* **API Framework:** FastAPI (Uvicorn ASGI Server)
* **Orchestration:** LangChain / LangChain Community
* **Parsing Engine:** PyPDF (Document Loaders)
* **Vector Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (Running locally on CPU)
* **Vector Store Database:** FAISS (Facebook AI Similarity Search)
* **Inference Model:** ChatGroq (`llama-3.3-70b-versatile`)

---

## Installation & Setup

### 1. Initialize Virtual Environment
Navigate to the project root directory and create a clean Python virtual environment:

```bash
# Create the virtual environment
python -m venv venv

# Activate the environment (Windows)
source venv/Scripts/activate
```

### 2. Install Dependencies
Install all required libraries using pip:
```bash
pip install -r requirements.txt
```

### 3.Configure Enviroment Variables
Create a file named .env in your root directory and supply your Groq credentials:
```code snippet
GROQ_API_KEY=your_actual_groq_api_key_here
```
---
## Running The Application 
To operate the pipeline, both the backend server and the frontend interface must run concurrently. Open two separate terminal sessions inside your activated virtual environment:
### Session 1: Start the FastAPI Backend
```Bash
uvicorn main:app --reload
```
The API gateway will initialize locally

### Session 2: Start the Streamlit Frontend
```Bash
streamlit run frontend/chat_ui.py
```
The web dashboard will automatically open as a new tab inside your default system browser.

## Operational Workflow
* 1.To interact with your data, execute the following steps sequentially in the web browser:
Stage Document: Drop a PDF file into the upload window inside the sidebar panel (DOCUMENT INGESTION).

* 2.Generate Index: Click EXECUTE INDEXING. The backend will automatically break down the document text, generate semantic matrices, and save a persistent folder matching your filename inside the embeddings/ directory.

* 3.Confirm Buffer Status: Look at the SYSTEM CONFIG box to ensure your filename shows up under ACTIVE MATRIX.

* 4.Transmit Queries: Enter your question in the text bar at the bottom of the dashboard and hit TRANSMIT to extract relevant context and generate responses.

* 5.Clear Active State: Click CLEAR ACTIVE BUFFER to flush the memory matrices and reset the interface for a fresh document load.

## System Limitations & Future Roadmap
This current architecture represents a foundational MVP. While highly functional for single-user local deployment, it currently operates with the following known constraints:

* **Stateless Operations (No Session Memory)**: The FastAPI backend currently treats every chat query as an isolated HTTP request. There is no conversational memory buffer (e.g., PostgreSQL or Redis) implemented on the server side. As a result, the LLM cannot currently resolve follow-up questions that rely on previous prompts.

* **Local Disk Reliance**: The vector store indices (.faiss and .pkl files) and raw PDFs are written directly to the local server's file system. This prevents the immediate containerization and horizontal scaling of the backend, as the disk layer would be wiped upon a Docker container restart.

* **Naïve Ingestion**: Document parsing relies on a flat character-count splitting strategy. It does not currently utilize metadata tracking, semantic chunking, or parent-child context retrieval, which can occasionally lead to lost context if a concept spans across a hard chunk boundary.
---

## Development Goals:

* Integrate LangChain ChatMessageHistory with a SQLite/Redis memory instance.

* Transition from local FAISS files to a dedicated vector database service (e.g., Pinecone, ChromaDB, or Qdrant).

* Implement advanced RAG chunking strategies and evaluate them using the Ragas framework.