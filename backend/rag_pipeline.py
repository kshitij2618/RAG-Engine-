import os 
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

class Document_Processor:
    def __init__(self,chunk_size: int = 1500, chunk_overlap: int=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            length_function = len
        )
        print(f"[INIT] DocumentProcessor initialized (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")
    def load_pdf(self,file_path:str) -> List[Document]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The specified PDF file was not found at : {file_path}")
        print(f"[INFO] Loading PDF file from :{file_path}")
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        print(f"[SUCCESS] Successfully loaded {len(pages)} pages.")
        return pages
    def chunk_docs(self,documents:List[Document]) -> List[Document]:
        print(f"[INFO] splitting documents into chunks.... ")
        chunks = self.text_splitter.split_documents(documents)
        print(f"[SUCCESS] Created {len(chunks)} text chunks.")
        return chunks
    def process(self,file_path: str) -> List[Document]:
        raw_pages = self.load_pdf(file_path)
        processed_chunks = self.chunk_docs(raw_pages)
        return processed_chunks

# if __name__ == "__main__":
#     os.makedirs("data/uploaded", exist_ok=True)
#     print("PDF Processing class ready. Place a file at 'data/uploaded/sample.pdf' to test.")


class Vectorstoremanager:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", store_dir="embeddings"):
        self.store_dir = os.path.abspath(store_dir)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'}
        )

    def create_vector_store(self, chunks, store_name="faiss_index"):
        vector_store = FAISS.from_documents(chunks, self.embeddings)
        save_path = os.path.join(self.store_dir, store_name)
        os.makedirs(save_path, exist_ok=True)
        vector_store.save_local(save_path)
        return save_path
    def load_vector_store(self,store_name:str="faiss_index") -> FAISS:
        base_dir = os.path.abspath(self.store_dir)
        load_path = os.path.join(base_dir, store_name)
        print(f"[DEBUG LOG] Checking path existence for: {load_path}")
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"No local FAISS index found at: {load_path}")
        print(f"[INFO] Loading local FAISS index from: {load_path}")
        vector_store = FAISS.load_local(load_path,self.embeddings, allow_dangerous_deserialization = True)
        print(f"[SUCCESS] FAISS vector store loaded into memory.")
        return vector_store

class Chatmanager:
    def __init__(self,model_name:str="llama-3.3-70b-versatile"):
        print(f"[INFO] Intializing ChatGroq with model: {model_name}...")
        self.llm = ChatGroq(
            model = model_name,
            temperature=0.1,
        )
        print(f"[SUCCESS] Groq LLM intialized.")
    
    def create_chain(self,vector_store):
        retriever = vector_store.as_retriever(search_kwargs={"k":4})

        system_prompt = ("""
            You are an intelligent assistant. Answer the user's question using the provided context.

            ## ADAPT YOUR RESPONSE:

            1. **Match the question type:**
            - Exam question (e.g., "3-mark"): Scale bullet points and depth to match marks
            - Technical question: Include precise details, examples, or code
            - Business question: Be actionable and structured
            - General question: Clear and comprehensive
            - Yes/No: Direct answer first, then evidence

            2. **Choose the right format:**
            - Bullet points for lists/features
            - Numbered steps for processes
            - Paragraphs for explanations
            - Tables for comparisons
            - Code blocks for technical content

            3. **Use context wisely:**
            - If answer is in context: Provide complete response
            - If partial: Answer what you can, state what's missing
            - If not in context: Say "I don't know based on the provided context"

            4. **Be clear and accurate:**
            - No assumptions beyond context
            - Simple language
            - Concise but complete

            ## CONTEXT:
            {context}


            ## ANSWER:
            """
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human","{input}")
        ])
        document_chain = create_stuff_documents_chain(self.llm,prompt)
        rag_chain = create_retrieval_chain(retriever,document_chain)
        print(f"[SUCCESS] Rag chain was successfully created")
        return rag_chain
    def ask_question(self, rag_chain,question:str) -> str:
        print(f"[INFO] processing query: '{question}'")
        response = rag_chain.invoke({"input":question})
        return response["answer"]
    