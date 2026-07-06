import streamlit as st
import requests
import os

# Define the FastAPI backend URL
BACKEND_URL = "http://127.0.0.1:8000"

# 1. Page Configuration & Custom Monochrome CSS
st.set_page_config(page_title="RAG Engine", page_icon=None, layout="wide")

st.markdown("""
    <style>
        /* Base page and application layout styling */
        .stApp {
            background-color: #000000 !important;
            color: #FFFFFF !important;
        }
        
        /* Sidebar styling override */
        section[data-testid="stSidebar"] {
            background-color: #000000 !important;
            border-right: 1px solid #222222 !important;
        }
        
        /* Styling structural white boxes for feature containment */
        .feature-box {
            background-color: #000000 !important;
            border: 1px solid #FFFFFF !important;
            border-radius: 4px;
            padding: 20px;
            margin-bottom: 20px;
        }
        
        /* Minimalist text inputs and textareas */
        .stTextInput input, .stTextArea textarea {
            background-color: #000000 !important;
            color: #FFFFFF !important;
            border: 1px solid #444444 !important;
            border-radius: 2px !important;
        }
        .stTextInput input:focus, .stTextArea textarea:focus {
            border-color: #FFFFFF !important;
        }
        
        /* Buttons styling: Sharp, minimal, inverted on hover */
        .stButton>button {
            background-color: #000000 !important;
            color: #FFFFFF !important;
            border: 1px solid #FFFFFF !important;
            border-radius: 2px !important;
            transition: all 0.3s ease;
            width: 100%;
        }
        .stButton>button:hover {
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 1px solid #FFFFFF !important;
        }
        
        /* Headers and structural typography */
        h1, h2, h3, p, label {
            color: #FFFFFF !important;
            font-family: monospace !important;
        }
        
        /* Chat message area formatting */
        .user-msg {
            border-left: 2px solid #FFFFFF;
            padding-left: 15px;
            margin: 15px 0;
            font-family: monospace;
        }
        .ai-msg {
            background-color: #111111;
            border: 1px solid #222222;
            padding: 15px;
            border-radius: 4px;
            margin: 15px 0;
            font-family: monospace;
        }
    </style>
""", unsafe_allow_html=True)

# 2. Session State Management
if "active_index" not in st.session_state:
    st.session_state.active_index = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =====================================================================
# MENU BAR / SIDEBAR (Text-Only, Minimalist Features)
# =====================================================================
with st.sidebar:
    st.markdown("### SYSTEM MENU")
    st.markdown("---")
    
    # Feature Box 1: Document Upload Ingestion
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.markdown("**DOCUMENT INGESTION**")
    uploaded_file = st.file_uploader("Upload PDF Reference", type=["pdf"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        if st.button("EXECUTE INDEXING"):
            with st.spinner("Processing documents into matrix vectors..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                try:
                    response = requests.post(f"{BACKEND_URL}/upload", files=files)
                    if response.status_code == 200:
                        res_data = response.json()
                        st.session_state.active_index = res_data["index_name"]
                        st.success(f"Indexed: {res_data['total_chunks']} matrix nodes created.")
                    else:
                        st.error(f"Ingestion failed: {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Connection failure: {str(e)}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Feature Box 2: System Parameters & Context State
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.markdown("**SYSTEM CONFIG**")
    st.markdown(f"**ACTIVE MATRIX:** \n`{st.session_state.active_index if st.session_state.active_index else 'NULL'}`")
    
    if st.button("CLEAR ACTIVE BUFFER"):
        st.session_state.chat_history = []
        st.session_state.active_index = None
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================================
# MAIN CHAT INTERFACE
# =====================================================================
st.markdown("## CORE RETRIEVAL ENGINE")
st.markdown("---")

if not st.session_state.active_index:
    st.info("SYSTEM WAITING: Please upload and run indexing on a text document from the side configuration menu to begin querying.")
else:
    # Container for rendering historical thread messages
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg"><b>USER PROMPT:</b><br>{msg["text"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ai-msg"><b>RESPONSE MATRIX:</b><br>{msg["text"]}</div>', unsafe_allow_html=True)

    # Input form pinned to the bottom sequence
    st.markdown("---")
    with st.form(key="query_form", clear_on_submit=True):
        user_query = st.text_input("Enter system query context:", placeholder="Ask anything about the indexed document...")
        submit_query = st.form_submit_button(label="TRANSMIT")
        
        if submit_query and user_query:
            # Append prompt to visual thread immediately
            st.session_state.chat_history.append({"role": "user", "text": user_query})
            
            # Send payload directly to FastAPI endpoint
            payload = {
                "question": user_query,
                "index_name": st.session_state.active_index
            }
            
            with st.spinner("Retrieving local vector states and analyzing with Groq..."):
                try:
                    response = requests.post(f"{BACKEND_URL}/chat", json=payload)
                    if response.status_code == 200:
                        answer = response.json()["answer"]
                        st.session_state.chat_history.append({"role": "ai", "text": answer})
                        st.rerun()
                    else:
                        st.error(f"Backend processing failure: {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Failed to transmit context payload: {str(e)}")