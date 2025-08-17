"""Main AI pipeline using LangGraph to orchestrate weather and RAG functionalities."""

from typing import Dict, Any, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain.tools import tool
from weather_service import WeatherService
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from llm_service import LLMService
from config import Config
import json

# Define the state schema for LangGraph
class PipelineState(TypedDict):
    user_input: str
    messages: List[Dict[str, Any]]
    intent_classification: Optional[Dict[str, Any]]
    intent: Optional[str]
    confidence: Optional[float]
    extracted_info: Optional[Dict[str, Any]]
    weather_data: Optional[str]
    document_context: Optional[List[str]]
    search_results: Optional[List[Dict[str, Any]]]
    data_source: Optional[str]
    response: Optional[str]
    error: Optional[str]

class AIPipeline:
    """Main AI pipeline orchestrating weather and RAG functionalities."""
    
    def __init__(self):
        """Initialize the AI pipeline with all required services."""
        try:
            # Validate configuration
            Config.validate()
            
            # Initialize services
            self.weather_service = WeatherService()
            self.pdf_processor = PDFProcessor()
            self.vector_store = VectorStore()
            self.llm_service = LLMService()
            
            # Initialize the graph
            self.graph = self._build_graph()
            
        except Exception as e:
            raise Exception(f"Error initializing AI pipeline: {str(e)}")
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        
        # Define the state structure with proper schema
        workflow = StateGraph(PipelineState)
        
        # Add nodes
        workflow.add_node("classify_intent", self._classify_intent)
        workflow.add_node("get_weather", self._get_weather)
        workflow.add_node("search_documents", self._search_documents)
        workflow.add_node("generate_response", self._generate_response)
        
        # Define the workflow with proper routing
        workflow.add_conditional_edges(
            "classify_intent",
            self._route_intent,
            {
                "get_weather": "get_weather",
                "search_documents": "search_documents"
            }
        )
        workflow.add_edge("get_weather", "generate_response")
        workflow.add_edge("search_documents", "generate_response")
        workflow.add_edge("generate_response", END)
        
        # Set entry point
        workflow.set_entry_point("classify_intent")
        
        return workflow.compile()
    
    def _classify_intent(self, state: PipelineState) -> PipelineState:
        """Classify user intent using LLM."""
        try:
            user_input = state["user_input"]
            intent_classification = self.llm_service.classify_intent(user_input)
            
            state["intent_classification"] = intent_classification
            state["intent"] = intent_classification.get("intent", "unknown")
            state["confidence"] = intent_classification.get("confidence", 0.0)
            state["extracted_info"] = intent_classification.get("extracted_info", {})
            
            return state
            
        except Exception as e:
            state["error"] = f"Error classifying intent: {str(e)}"
            return state
    
    def _route_intent(self, state: PipelineState) -> str:
        """Route to appropriate node based on intent."""
        intent = state.get("intent", "unknown")
        confidence = state.get("confidence", 0.0)
        
        # If confidence is too low, default to document search
        if confidence < 0.6:
            return "search_documents"
        
        if intent == "weather":
            return "get_weather"
        elif intent == "document":
            return "search_documents"
        else:
            return "search_documents"
    
    def _get_weather(self, state: PipelineState) -> PipelineState:
        """Get weather information."""
        try:
            extracted_info = state.get("extracted_info", {})
            city = extracted_info.get("city", "London")  # Default city
            
            weather_info = self.weather_service.get_weather_summary(city)
            state["weather_data"] = weather_info
            state["data_source"] = "weather_api"
            
            return state
            
        except Exception as e:
            state["error"] = f"Error getting weather: {str(e)}"
            return state
    
    def _search_documents(self, state: PipelineState) -> PipelineState:
        """Search documents using RAG."""
        try:
            user_input = state["user_input"]
            
            # Search for relevant documents
            search_results = self.vector_store.search_similar(user_input, top_k=3)
            
            if search_results:
                # Extract context from search results
                context = [result["text"] for result in search_results]
                state["document_context"] = context
                state["search_results"] = search_results
                state["data_source"] = "document_rag"
            else:
                state["document_context"] = []
                state["search_results"] = []
                state["data_source"] = "no_documents_found"
            
            return state
            
        except Exception as e:
            state["error"] = f"Error searching documents: {str(e)}"
            return state
    
    def _generate_response(self, state: PipelineState) -> PipelineState:
        """Generate final response using LLM."""
        try:
            user_input = state.get("user_input", "")
            
            if state.get("data_source") == "weather_api":
                # Generate response for weather queries
                weather_data = state.get("weather_data", "")
                response = self.llm_service.generate_response(
                    [{"role": "user", "content": f"Based on this weather data: {weather_data}\n\nUser asked: {user_input}"}],
                    "You are a helpful weather assistant. Provide clear, informative weather information."
                )
                
                # Evaluate response using LangSmith
                evaluation = self.llm_service.evaluate_response(
                    question=user_input,
                    response=response,
                    context=[weather_data]
                )
                
            elif state.get("data_source") == "document_rag":
                # Generate response for document queries
                context = state.get("document_context", [])
                response = self.llm_service.answer_question_with_context(user_input, context)
                
                # Evaluate response using LangSmith
                evaluation = self.llm_service.evaluate_response(
                    question=user_input,
                    response=response,
                    context=context
                )
                
            else:
                # Fallback response
                response = "I couldn't determine how to process your request. Please try asking about weather or uploading a document to ask questions about."
                evaluation = {"evaluated": False, "reason": "No data source identified"}
            
            return {
                **state,
                "response": response,
                "langsmith_evaluation": evaluation
            }
            
        except Exception as e:
            return {
                **state,
                "error": f"Error generating response: {str(e)}",
                "response": "I encountered an error while generating a response. Please try again."
            }
    
    def process_query(self, user_input: str) -> Dict[str, Any]:
        """
        Process a user query through the pipeline.
        
        Args:
            user_input: User's input text
            
        Returns:
            Pipeline response with all relevant information
        """
        try:
            # Initialize state
            initial_state = PipelineState(
                user_input=user_input,
                messages=[],
                intent_classification=None,
                intent=None,
                confidence=None,
                extracted_info=None,
                weather_data=None,
                document_context=None,
                search_results=None,
                data_source=None,
                response=None,
                error=None
            )
            
            # Run the pipeline
            result = self.graph.invoke(initial_state)
            
            return result
            
        except Exception as e:
            return {
                "error": f"Pipeline execution error: {str(e)}",
                "response": "I encountered an error while processing your request. Please try again."
            }
    
    def add_documents(self, pdf_path: str) -> Dict[str, Any]:
        """
        Add documents to the vector store for RAG functionality.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Processing results
        """
        try:
            # Process PDF
            documents = self.pdf_processor.process_pdf(pdf_path)
            
            # Add to vector store
            doc_ids = self.vector_store.add_documents(documents)
            
            # Get summary
            summary = self.pdf_processor.get_document_summary(documents)
            
            return {
                "success": True,
                "documents_processed": len(documents),
                "document_ids": doc_ids,
                "summary": summary
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the pipeline and its components."""
        try:
            return {
                "pipeline": "AI Pipeline with Weather and RAG",
                "llm_model": self.llm_service.get_model_info(),
                "vector_store_info": self.vector_store.get_collection_info(),
                "services": {
                    "weather_service": "OpenWeatherMap API",
                    "pdf_processor": "PyPDF with LangChain text splitting",
                    "vector_store": "Qdrant with OpenAI embeddings",
                    "llm_service": "OpenAI GPT models"
                }
            }
            
        except Exception as e:
            return {
                "error": f"Error getting pipeline info: {str(e)}"
            }
