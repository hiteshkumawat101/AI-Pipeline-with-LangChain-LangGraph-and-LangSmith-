"""Test cases for the AI pipeline components."""

import pytest
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
from weather_service import WeatherService
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from llm_service import LLMService
from ai_pipeline import AIPipeline
from config import Config
import requests

class TestWeatherService:
    """Test cases for WeatherService."""
    
    @patch('weather_service.requests.get')
    def test_get_current_weather_success(self, mock_get):
        """Test successful weather data retrieval."""
        # Mock successful API response
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "London",
            "sys": {"country": "GB"},
            "main": {
                "temp": 20.5,
                "feels_like": 19.8,
                "humidity": 65,
                "pressure": 1013
            },
            "weather": [{"description": "scattered clouds"}],
            "wind": {"speed": 3.2, "deg": 180},
            "visibility": 10000,
            "dt": 1640995200
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        # Mock config
        with patch.object(Config, 'OPENWEATHER_API_KEY', 'test_key'):
            service = WeatherService()
            result = service.get_current_weather("London")
            
            assert result["city"] == "London"
            assert result["temperature"] == 20.5
            assert result["description"] == "scattered clouds"
    
    @patch('weather_service.requests.get')
    def test_get_current_weather_api_error(self, mock_get):
        """Test handling of API errors."""
        mock_get.side_effect = requests.RequestException("API Error")
        
        with patch.object(Config, 'OPENWEATHER_API_KEY', 'test_key'):
            service = WeatherService()
            
            with pytest.raises(Exception, match="Failed to fetch weather data: API Error"):
                service.get_current_weather("London")

class TestPDFProcessor:
    """Test cases for PDFProcessor."""
    
    def test_chunk_text(self):
        """Test text chunking functionality."""
        processor = PDFProcessor(chunk_size=100, chunk_overlap=20)
        text = "This is a test document. " * 10  # Create text longer than chunk size
        
        documents = processor.chunk_text(text)
        
        assert len(documents) > 1
        assert all(isinstance(doc.page_content, str) for doc in documents)
        assert all(doc.metadata["source"] == "pdf_document" for doc in documents)
    
    def test_get_document_summary(self):
        """Test document summary generation."""
        processor = PDFProcessor()
        documents = [
            Mock(page_content="Test content 1", metadata={}),
            Mock(page_content="Test content 2", metadata={})
        ]
        
        summary = processor.get_document_summary(documents)
        
        assert summary["total_chunks"] == 2
        assert summary["total_characters"] > 0
        assert "average_chunk_size" in summary

class TestLLMService:
    """Test cases for LLMService."""
    
    @patch('llm_service.ChatOpenAI')
    def test_generate_response(self, mock_chat_openai):
        """Test LLM response generation."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Generated response"
        mock_llm.invoke.return_value = mock_response
        mock_chat_openai.return_value = mock_llm
        
        with patch.object(Config, 'OPENAI_API_KEY', 'test_key'):
            service = LLMService()
            messages = [{"role": "user", "content": "Hello"}]
            
            result = service.generate_response(messages)
            
            assert result == "Generated response"
    
    def test_answer_question_with_context(self):
        """Test question answering with context."""
        with patch.object(LLMService, 'generate_response') as mock_generate:
            mock_generate.return_value = "Answer based on context"
            
            service = LLMService()
            context = ["Context 1", "Context 2"]
            question = "What is this about?"
            
            result = service.answer_question_with_context(question, context)
            
            assert result == "Answer based on context"
    
    @patch('llm_service.LANGSMITH_AVAILABLE', True)
    @patch('llm_service.Config.LANGSMITH_API_KEY', 'test_key')
    @patch('llm_service.Config.LANGSMITH_PROJECT', 'test_project')
    @patch('llm_service.Client')
    def test_evaluate_response_success(self, mock_client):
        """Test successful LangSmith response evaluation."""
        mock_client_instance = Mock()
        mock_client.return_value = mock_client_instance
        
        mock_run = Mock()
        mock_run.id = "test_run_id"
        mock_client_instance.create_run.return_value = mock_run
        
        service = LLMService()
        question = "What's the weather like?"
        response = "It's sunny today."
        context = ["Weather data: sunny, 25°C"]
        
        result = service.evaluate_response(question, response, context=context)
        
        assert result["evaluated"] is True
        assert result["question"] == question
        assert result["response"] == response
        assert result["context"] == context
        assert result["langsmith_project"] == "test_project"
        assert result["langsmith_run_id"] == "test_run_id"
        assert "langsmith_url" in result
    
    @patch('llm_service.LANGSMITH_AVAILABLE', False)
    def test_evaluate_response_langsmith_not_available(self):
        """Test evaluation when LangSmith is not available."""
        service = LLMService()
        result = service.evaluate_response("test", "test response")
        
        assert result["evaluated"] is False
        assert result["reason"] == "LangSmith not available or not configured"
    
    @patch('llm_service.LANGSMITH_AVAILABLE', True)
    @patch('llm_service.Config.LANGSMITH_API_KEY', None)
    def test_evaluate_response_no_api_key(self):
        """Test evaluation when LangSmith API key is not configured."""
        service = LLMService()
        result = service.evaluate_response("test", "test response")
        
        assert result["evaluated"] is False
        assert result["reason"] == "LangSmith not available or not configured"
    
    def test_get_langsmith_status(self):
        """Test LangSmith status information."""
        with patch.object(Config, 'LANGSMITH_API_KEY', 'test_key'):
            with patch.object(Config, 'LANGSMITH_PROJECT', 'test_project'):
                service = LLMService()
                status = service.get_langsmith_status()
                
                assert "available" in status
                assert "configured" in status
                assert "project" in status
                assert "api_key_present" in status

class TestVectorStore:
    """Test cases for VectorStore."""
    
    @patch('vector_store.QdrantClient')
    @patch('vector_store.OpenAIEmbeddings')
    def test_add_documents(self, mock_embeddings, mock_client):
        """Test adding documents to vector store."""
        mock_client_instance = Mock()
        mock_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value = Mock(collections=[])
        
        mock_embeddings_instance = Mock()
        mock_embeddings.return_value = mock_embeddings_instance
        mock_embeddings_instance.embed_documents.return_value = [[0.1, 0.2, 0.3]]
        
        with patch.object(Config, 'OPENAI_API_KEY', 'test_key'):
            store = VectorStore()
            
            from langchain.schema import Document
            documents = [Document(page_content="Test", metadata={})]
            
            result = store.add_documents(documents)
            
            assert len(result) == 1
            assert result[0] == "0"
    
    @patch('vector_store.QdrantClient')
    @patch('vector_store.OpenAIEmbeddings')
    def test_search_similar(self, mock_embeddings, mock_client):
        """Test similarity search functionality."""
        mock_client_instance = Mock()
        mock_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value = Mock(collections=[])
        
        mock_embeddings_instance = Mock()
        mock_embeddings.return_value = mock_embeddings_instance
        mock_embeddings_instance.embed_query.return_value = [0.1, 0.2, 0.3]
        
        # Mock search results
        mock_search_result = Mock()
        mock_search_result.payload = {"text": "Test text", "metadata": {}}
        mock_search_result.score = 0.95
        mock_search_result.id = 1
        mock_client_instance.search.return_value = [mock_search_result]
        
        with patch.object(Config, 'OPENAI_API_KEY', 'test_key'):
            store = VectorStore()
            
            result = store.search_similar("test query")
            
            assert len(result) == 1
            assert result[0]["text"] == "Test text"
            assert result[0]["score"] == 0.95

class TestAIPipeline:
    """Test cases for AIPipeline."""
    
    @patch('ai_pipeline.WeatherService')
    @patch('ai_pipeline.PDFProcessor')
    @patch('ai_pipeline.VectorStore')
    @patch('ai_pipeline.LLMService')
    def test_pipeline_initialization(self, mock_llm, mock_vector, mock_pdf, mock_weather):
        """Test pipeline initialization."""
        with patch.object(Config, 'validate') as mock_validate:
            mock_validate.return_value = True
            
            pipeline = AIPipeline()
            
            assert pipeline.weather_service is not None
            assert pipeline.pdf_processor is not None
            assert pipeline.vector_store is not None
            assert pipeline.llm_service is not None
    
    @patch('ai_pipeline.WeatherService')
    @patch('ai_pipeline.PDFProcessor')
    @patch('ai_pipeline.VectorStore')
    @patch('ai_pipeline.LLMService')
    def test_process_query_weather(self, mock_llm, mock_vector, mock_pdf, mock_weather):
        """Test processing weather queries."""
        # Mock services
        mock_llm_instance = Mock()
        mock_llm_instance.classify_intent.return_value = {
            "intent": "weather",
            "confidence": 0.9,
            "extracted_info": {"city": "London"}
        }
        mock_llm.return_value = mock_llm_instance
        
        mock_weather_instance = Mock()
        mock_weather_instance.get_weather_summary.return_value = "Weather in London: Sunny"
        mock_weather.return_value = mock_weather_instance
        
        mock_llm_instance.generate_response.return_value = "It's sunny in London!"
        
        with patch.object(Config, 'validate') as mock_validate:
            mock_validate.return_value = True
            
            pipeline = AIPipeline()
            result = pipeline.process_query("What's the weather like in London?")
            
            assert "response" in result
            assert result["intent"] == "weather"
    
    @patch('ai_pipeline.WeatherService')
    @patch('ai_pipeline.PDFProcessor')
    @patch('ai_pipeline.VectorStore')
    @patch('ai_pipeline.LLMService')
    def test_process_query_document(self, mock_llm, mock_vector, mock_pdf, mock_weather):
        """Test processing document queries."""
        # Mock services
        mock_llm_instance = Mock()
        mock_llm_instance.classify_intent.return_value = {
            "intent": "document",
            "confidence": 0.8,
            "extracted_info": {}
        }
        mock_llm_instance.answer_question_with_context.return_value = "Based on the document..."
        mock_llm.return_value = mock_llm_instance
        
        mock_vector_instance = Mock()
        mock_vector_instance.search_similar.return_value = [
            {"text": "Document content", "score": 0.9}
        ]
        mock_vector.return_value = mock_vector_instance
        
        with patch.object(Config, 'validate') as mock_validate:
            mock_validate.return_value = True
            
            pipeline = AIPipeline()
            result = pipeline.process_query("What does the document say?")
            
            assert "response" in result
            assert result["intent"] == "document"

class TestConfig:
    """Test cases for Config class."""
    
    def test_config_validation_missing_keys(self):
        """Test configuration validation with missing keys."""
        with patch.object(Config, 'OPENAI_API_KEY', None):
            with pytest.raises(ValueError, match="Missing required environment variables"):
                Config.validate()
    
    def test_config_validation_success(self):
        """Test successful configuration validation."""
        with patch.object(Config, 'OPENAI_API_KEY', 'test_key'):
            with patch.object(Config, 'OPENWEATHER_API_KEY', 'test_weather_key'):
                result = Config.validate()
                assert result is True

if __name__ == "__main__":
    pytest.main([__file__])
