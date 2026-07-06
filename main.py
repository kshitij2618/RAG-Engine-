 
import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Import the RAG components we built in rag_pipeline
from backend.rag_pipeline import Document_Processor, Vectorstoremanager, Chatmanager

# Load environment variables from .env file (e.g., GROQ_API_KEY)
load_dotenv()

app = FastAPI(
    title="RAG Chatbot Backend",
    description="FastAPI backend for processing PDFs and answering queries using LangChain and Groq",
    version="1.0.0"
)

# Enable CORS so your Streamlit frontend can communicate with the backend smoothly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with specific frontend domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define directories based on your layout
UPLOAD_DIR = "data/uploaded"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize managers globally so heavy models (like HuggingFace Embeddings) 
# are loaded into memory exactly ONCE when the server starts.
print("[STARTUP] Initializing RAG pipeline components...")
doc_processor = Document_Processor(chunk_size=1500, chunk_overlap=200)
vector_manager = Vectorstoremanager(model_name="sentence-transformers/all-MiniLM-L6-v2")
chat_manager = Chatmanager(model_name="llama-3.3-70b-versatile")
print("[STARTUP] All components initialized successfully.")

# Pydantic schema for incoming chat requests (Pydantic v2 compatible)
class ChatRequest(BaseModel):
    question: str
    index_name: str = "faiss_index"

# =====================================================================
# ENDPOINT 1: UPLOAD AND PROCESS PDF
# =====================================================================
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Uploads a PDF document, chunks it, embeds it, and updates the FAISS index.
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF files are supported.")
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    try:
        # 1. Save the uploaded file to the local directory
        print(f"[API] Receiving file: {file.filename}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # 2. Process the PDF (Load and Chunk)
        chunks = doc_processor.process(file_path)
        
        # 3. Embed chunks and save to FAISS index
        # Using the filename (minus .pdf) as a unique folder name for multi-document capability
        index_name = os.path.splitext(file.filename)[0]
        vector_manager.create_vector_store(chunks, store_name=index_name)
        
        return {
            "status": "success",
            "message": f"File '{file.filename}' processed and indexed successfully.",
            "index_name": index_name,
            "total_chunks": len(chunks)
        }
        
    except Exception as e:
        print(f"[API ERROR] Failed to process upload: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

# =====================================================================
# ENDPOINT 2: CHAT / QUERY DOCUMENT
# =====================================================================
@app.post("/chat")
async def chat_with_doc(request: ChatRequest):
    """
    Queries the vector store associated with a specific document index.
    """
    # DEBUG LOG: See exactly what the frontend transmitted
    print(f"[API] Chat endpoint received index_name: '{request.index_name}'")
    
    try:
        # Clean the string in case any trailing whitespace or extension got slipped in
        clean_index_name = request.index_name.strip().replace(".pdf", "")
        
        # 1. Load the requested FAISS vector index
        vector_store = vector_manager.load_vector_store(store_name=clean_index_name)
        
        # 2. Build the retrieval chain dynamically
        rag_chain = chat_manager.create_chain(vector_store)
        
        # 3. Get the answer from the pipeline
        answer = chat_manager.ask_question(rag_chain, request.question)
        
        return {
            "status": "success",
            "answer": answer
        }
        
    except FileNotFoundError as e:
        print(f"[API ERROR] FileNotFoundError caught: {str(e)}")
        raise HTTPException(
            status_code=444, 
            detail=f"Vector index '{request.index_name}' not found on server disk layer."
        )
    except Exception as e:
        print(f"[API ERROR] Failed to generate response: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error running query: {str(e)}")

# Root route for health check
@app.get("/")
def read_root():
    return {"status": "online", "message": "FastAPI RAG Backend is running perfectly."}