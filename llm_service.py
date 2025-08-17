"""LLM service for interacting with OpenAI language models."""

from typing import List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from config import Config
import json

# LangSmith integration
try:
    from langsmith import Client
    from langsmith.evaluation import evaluate
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False

class LLMService:
    """Service for interacting with OpenAI language models."""
    
    def __init__(self, model: str = None, temperature: float = 0.7):
        """
        Initialize the LLM service.
        
        Args:
            model: OpenAI model to use
            temperature: Temperature for response generation
        """
        self.model = model or Config.OPENAI_MODEL
        self.temperature = temperature
        
        if not Config.OPENAI_API_KEY:
            raise ValueError("OpenAI API key is required")
        
        self.llm = ChatOpenAI(
            openai_api_key=Config.OPENAI_API_KEY,
            model_name=self.model,
            temperature=self.temperature
        )
    
    def generate_response(self, messages: List[Dict[str, str]], system_prompt: str = None) -> str:
        """
        Generate a response using the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            system_prompt: Optional system prompt
            
        Returns:
            Generated response text
        """
        try:
            # Convert messages to LangChain format
            langchain_messages = []
            
            if system_prompt:
                langchain_messages.append(SystemMessage(content=system_prompt))
            
            for message in messages:
                if message['role'] == 'user':
                    langchain_messages.append(HumanMessage(content=message['content']))
                elif message['role'] == 'assistant':
                    langchain_messages.append(SystemMessage(content=message['content']))
            
            # Generate response
            response = self.llm.invoke(langchain_messages)
            return response.content
            
        except Exception as e:
            raise Exception(f"Error generating LLM response: {str(e)}")
    
    def answer_question_with_context(self, question: str, context: List[str]) -> str:
        """
        Answer a question using provided context.
        
        Args:
            question: The question to answer
            context: List of context strings
            
        Returns:
            Generated answer
        """
        try:
            # Prepare context
            context_text = "\n\n".join(context)
            
            system_prompt = """You are a helpful AI assistant. Answer the user's question based on the provided context. 
            If the context doesn't contain enough information to answer the question, say so. 
            Be concise and accurate in your response."""
            
            messages = [
                {
                    "role": "user",
                    "content": f"Context:\n{context_text}\n\nQuestion: {question}"
                }
            ]
            
            return self.generate_response(messages, system_prompt)
            
        except Exception as e:
            raise Exception(f"Error answering question with context: {str(e)}")
    
    def summarize_text(self, text: str, max_length: int = 200) -> str:
        """
        Summarize a given text.
        
        Args:
            text: Text to summarize
            max_length: Maximum length of summary
            
        Returns:
            Generated summary
        """
        try:
            system_prompt = f"You are a helpful AI assistant. Summarize the following text in {max_length} characters or less. Be concise and capture the main points."
            
            messages = [
                {
                    "role": "user",
                    "content": f"Please summarize this text:\n\n{text}"
                }
            ]
            
            return self.generate_response(messages, system_prompt)
            
        except Exception as e:
            raise Exception(f"Error summarizing text: {str(e)}")
    
    def classify_intent(self, user_input: str) -> Dict[str, Any]:
        """
        Classify user input to determine intent (weather query vs document query).
        
        Args:
            user_input: User's input text
            
        Returns:
            Dictionary with intent classification and confidence
        """
        try:
            system_prompt = """You are an intent classifier. Determine if the user's input is asking about:
            1. Weather information (e.g., "What's the weather like?", "How's the weather in London?")
            2. Document-related questions (e.g., "What does the document say about...?", "Can you explain...?")
            
            Respond with a JSON object containing:
            - "intent": either "weather" or "document"
            - "confidence": a number between 0 and 1
            - "reasoning": brief explanation of your classification
            - "extracted_info": any relevant information extracted (e.g., city name for weather)"""
            
            messages = [
                {
                    "role": "user",
                    "content": f"Classify this user input: {user_input}"
                }
            ]
            
            response = self.generate_response(messages, system_prompt)
            
            # Try to parse JSON response
            try:
                # Extract JSON from response if it's wrapped in markdown
                if "```json" in response:
                    json_start = response.find("```json") + 7
                    json_end = response.find("```", json_start)
                    json_str = response[json_start:json_end].strip()
                else:
                    json_str = response.strip()
                
                return json.loads(json_str)
                
            except json.JSONDecodeError:
                # Fallback: return a structured response
                return {
                    "intent": "unknown",
                    "confidence": 0.0,
                    "reasoning": "Failed to parse LLM response",
                    "extracted_info": {}
                }
                
        except Exception as e:
            raise Exception(f"Error classifying intent: {str(e)}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current LLM model.
        
        Returns:
            Model information
        """
        return {
            "model": self.model,
            "temperature": self.temperature,
            "provider": "OpenAI"
        }
    
    def evaluate_response(self, question: str, response: str, expected_response: str = None, 
                         context: List[str] = None) -> Dict[str, Any]:
        """
        Evaluate LLM response using LangSmith.
        
        Args:
            question: The original question
            response: The generated response
            expected_response: Expected response for comparison (optional)
            context: Context used for generation (optional)
            
        Returns:
            Evaluation results
        """
        if not LANGSMITH_AVAILABLE or not Config.LANGSMITH_API_KEY:
            return {
                "evaluated": False,
                "reason": "LangSmith not available or not configured"
            }
        
        try:
            client = Client()
            
            # Create evaluation criteria
            evaluation_criteria = {
                "relevance": "How relevant is the response to the question?",
                "accuracy": "How accurate is the information provided?",
                "completeness": "Does the response fully address the question?",
                "clarity": "Is the response clear and understandable?"
            }
            
            # Evaluate response
            evaluation_result = {
                "question": question,
                "response": response,
                "expected": expected_response,
                "context": context,
                "evaluation_criteria": evaluation_criteria,
                "evaluated": True,
                "langsmith_project": Config.LANGSMITH_PROJECT
            }
            
            # Log to LangSmith for monitoring
            if Config.LANGSMITH_PROJECT:
                try:
                    # Create a run in LangSmith
                    run = client.create_run(
                        project_name=Config.LANGSMITH_PROJECT,
                        name="llm_response_evaluation",
                        inputs={"question": question, "context": context},
                        outputs={"response": response},
                        tags=["evaluation", "llm_service"]
                    )
                    evaluation_result["langsmith_run_id"] = str(run.id)
                    evaluation_result["langsmith_url"] = f"https://smith.langchain.com/runs/{run.id}"
                except Exception as e:
                    evaluation_result["langsmith_error"] = str(e)
            
            return evaluation_result
            
        except Exception as e:
            return {
                "evaluated": False,
                "error": str(e),
                "reason": "Failed to evaluate response"
            }
    
    def get_langsmith_status(self) -> Dict[str, Any]:
        """
        Get LangSmith integration status.
        
        Returns:
            Status information
        """
        return {
            "available": LANGSMITH_AVAILABLE,
            "configured": bool(Config.LANGSMITH_API_KEY),
            "project": Config.LANGSMITH_PROJECT,
            "api_key_present": bool(Config.LANGSMITH_API_KEY)
        }
