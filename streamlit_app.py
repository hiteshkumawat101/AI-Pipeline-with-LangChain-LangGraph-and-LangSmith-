"""Streamlit web application for the AI pipeline."""

import streamlit as st
import os
import tempfile
from typing import List, Dict, Any
import json
from ai_pipeline import AIPipeline
from config import Config

# Page configuration
st.set_page_config(
    page_title="AI Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set dark theme
st.markdown("""
<style>
    /* Dark theme configuration */
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Force dark background */
    .main .block-container {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Sidebar dark background */
    .css-1d391kg, .css-1lcbmhc {
        background-color: #0e1117 !important;
        color: #ffffff !important;
    }
    
    .main-header {
        font-size: 2.5rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border: 1px solid #333;
    }
    
    .user-message {
        background-color: #1e1e1e;
        border-left: 4px solid #00d4aa;
        color: #ffffff;
    }
    
    .assistant-message {
        background-color: #2d2d2d;
        border-left: 4px solid #ff6b6b;
        color: #ffffff;
    }
    
    .info-box {
        background-color: #1e3a5f;
        border: 1px solid #4a9eff;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
        color: #ffffff;
    }
    
    .error-box {
        background-color: #5f1e1e;
        border: 1px solid #ff4a4a;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
        color: #ffffff;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #0e1117;
    }
    
    /* Chat input styling */
    .stChatInput {
        background-color: #1e1e1e;
        border: 1px solid #333;
        color: #ffffff;
    }
    
    /* Button styling */
    .stButton > button {
        background-color: #00d4aa;
        color: #000000;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    
    .stButton > button:hover {
        background-color: #00b894;
        color: #ffffff;
    }
    
    /* File uploader styling */
    .stFileUploader {
        background-color: #1e1e1e;
        border: 1px solid #333;
        border-radius: 0.5rem;
        padding: 1rem;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #2d2d2d;
        color: #ffffff;
        border: 1px solid #333;
        border-radius: 0.5rem;
    }
    
    /* Success/Error message styling */
    .stSuccess {
        background-color: #1e5f1e;
        color: #ffffff;
        border: 1px solid #4aff4a;
        border-radius: 0.5rem;
        padding: 1rem;
    }
    
    .stError {
        background-color: #5f1e1e;
        color: #ffffff;
        border: 1px solid #ff4a4a;
        border-radius: 0.5rem;
        padding: 1rem;
    }
    
    /* Info message styling */
    .stInfo {
        background-color: #1e3a5f;
        color: #ffffff;
        border: 1px solid #4a9eff;
        border-radius: 0.5rem;
        padding: 1rem;
    }
    
    /* Override Streamlit's default colors */
    .stMarkdown, .stText, .stHeader {
        color: #ffffff !important;
    }
    
    /* Dark theme for all Streamlit elements */
    .stApp > div > div > div > div {
        background-color: #0e1117 !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False

def initialize_pipeline():
    """Initialize the AI pipeline."""
    try:
        if st.session_state.pipeline is None:
            with st.spinner("Initializing AI Pipeline..."):
                st.session_state.pipeline = AIPipeline()
            st.success("AI Pipeline initialized successfully!")
        return st.session_state.pipeline
    except Exception as e:
        st.error(f"Failed to initialize AI pipeline: {str(e)}")
        return None

def display_chat_message(role: str, content: str, metadata: Dict[str, Any] = None):
    """Display a chat message with proper styling."""
    if role == "user":
        st.chat_message("user").write(content)
    else:
        with st.chat_message("assistant"):
            st.write(content)
            
            # Display metadata if available
            if metadata and metadata.get("langsmith_evaluation"):
                with st.expander("🔍 LangSmith Evaluation"):
                    eval_data = metadata["langsmith_evaluation"]
                    if eval_data.get("evaluated"):
                        st.success("✅ Response evaluated by LangSmith")
                        st.json(eval_data)
                        
                        # Show LangSmith URL if available
                        if eval_data.get("langsmith_url"):
                            st.markdown(f"**View in LangSmith:** [Open Run]({eval_data['langsmith_url']})")
                    else:
                        st.warning(f"⚠️ Evaluation not available: {eval_data.get('reason', 'Unknown')}")
            
            # Display intent classification if available
            if metadata and metadata.get("intent_classification"):
                with st.expander("🎯 Intent Analysis"):
                    intent_data = metadata["intent_classification"]
                    st.json(intent_data)

def handle_file_upload():
    """Handle PDF file upload and processing."""
    st.subheader("📚 Upload PDF Documents")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=['pdf'],
        help="Upload a PDF document to enable RAG functionality"
    )
    
    if uploaded_file is not None:
        if st.button("Process PDF"):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # Process the PDF
                pipeline = initialize_pipeline()
                if pipeline:
                    with st.spinner("Processing PDF..."):
                        result = pipeline.add_documents(tmp_path)
                    
                    if result["success"]:
                        st.session_state.documents_loaded = True
                        st.success(f"✅ PDF processed successfully!")
                        st.info(f"**Summary:** {result['documents_processed']} chunks created")
                        
                        # Display processing summary
                        with st.expander("📊 Processing Details"):
                            st.json(result["summary"])
                    else:
                        st.error(f"❌ Failed to process PDF: {result['error']}")
                
                # Clean up temporary file
                os.unlink(tmp_path)
                
            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")

def display_pipeline_info():
    # """Display information about the AI pipeline."""
    # st.subheader("🔧 Pipeline Information")
    
    pipeline = initialize_pipeline()
    # if pipeline:
    #     try:
    #         info = pipeline.get_pipeline_info()
            
    #         # Display pipeline overview
    #         col1, col2 = st.columns(2)
            
    #         with col1:
    #             st.info(f"**Pipeline:** {info['pipeline']}")
    #             st.info(f"**LLM Model:** {info['llm_model']['model']}")
            
    #         with col2:
    #             st.info(f"**Vector Store:** {info['vector_store_info']['name']}")
    #             st.info(f"**Documents:** {info['vector_store_info']['points_count']}")
            
    #         # Display detailed information
    #         with st.expander("📋 Detailed Information"):
    #             st.json(info)
                
    #     except Exception as e:
    #         st.error(f"Error getting pipeline info: {str(e)}")

def main():
    """Main application function."""
    st.markdown('<h1 class="main-header">🤖 AI Pipeline Demo</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar
    with st.sidebar:
        # st.header("⚙️ Configuration")
        
        # # Check environment variables
        # st.subheader("🔑 API Keys")
        openai_key = Config.OPENAI_API_KEY
        weather_key = Config.OPENWEATHER_API_KEY
        
        # if openai_key:
        #     st.success("✅ OpenAI API Key: Configured")
        # else:
        #     st.error("❌ OpenAI API Key: Missing")
            
        # if weather_key:
        #     st.success("✅ OpenWeather API Key: Configured")
        # else:
        #     st.error("❌ OpenWeather API Key: Missing")
        
        # File upload section
        handle_file_upload()
        
        # Pipeline info
        display_pipeline_info()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    # Main chat interface
    st.subheader("💬 Chat Interface")
    
    # Initialize pipeline
    pipeline = initialize_pipeline()
    if not pipeline:
        # st.error("❌ AI Pipeline not available. Please check your configuration.")
        return
    
    # LangSmith Status (moved here after pipeline initialization)
    with st.sidebar:
        st.subheader("📊 LangSmith Monitoring")
        try:
            langsmith_status = pipeline.llm_service.get_langsmith_status()
            
            if langsmith_status.get("configured"):
                st.success("✅ LangSmith: Configured")
                st.info(f"**Project:** {langsmith_status.get('project', 'N/A')}")
                
                if langsmith_status.get("available"):
                    st.success("✅ LangSmith Client: Available")
                else:
                    st.warning("⚠️ LangSmith Client: Not Available")
            else:
                st.warning("⚠️ LangSmith: Not Configured")
                st.info("Set LANGSMITH_API_KEY in .env to enable monitoring")
        except Exception as e:
            st.error(f"❌ Error checking LangSmith status: {str(e)}")
    
    # Display chat messages
    for message in st.session_state.messages:
        display_chat_message(
            message["role"],
            message["content"],
            message.get("metadata", {})
        )
    
    # Chat input
    user_input = st.chat_input("Ask me about the weather or upload a PDF and ask questions about it!")
    
    if user_input:
        # Add user message to chat
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })
        
        # Display user message
        display_chat_message("user", user_input)
        
        # Process query through pipeline
        with st.spinner("🤔 Processing your request..."):
            try:
                result = pipeline.process_query(user_input)
                
                if "error" in result:
                    # st.error(f"❌ Error: {result['error']}")
                    response = result.get("response", "I encountered an error. Please try again.")
                else:
                    response = result.get("response", "I couldn't generate a response. Please try again.")
                
                # Add assistant message to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "metadata": result
                })
                
                # Display assistant message
                display_chat_message("assistant", response, result)
                
            except Exception as e:
                error_msg = f"❌ Pipeline error: {str(e)}"
                st.error(error_msg)
                
                # Add error message to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "I encountered an error while processing your request. Please try again.",
                    "metadata": {"error": str(e)}
                })
    
    # Help section
    # with st.expander("❓ How to use this application"):
    #     st.markdown("""
    #     **This AI Pipeline can help you with two types of queries:**
        
    #     🌤️ **Weather Queries:**
    #     - "What's the weather like in London?"
    #     - "How's the weather in New York?"
    #     - "Tell me about the weather in Tokyo"
        
    #     📚 **Document Queries (after uploading a PDF):**
    #     - "What does the document say about..."
    #     - "Can you explain..."
    #     - "Summarize the main points"
        
    #     **Steps to get started:**
    #     1. Make sure you have valid API keys configured
    #     2. Upload a PDF document in the sidebar (optional)
    #     3. Start chatting! The AI will automatically determine if you're asking about weather or documents
    #     """)

if __name__ == "__main__":
    main()
