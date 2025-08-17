#!/usr/bin/env python3
"""
Demo script for the AI Pipeline.
This script demonstrates the core functionality without requiring the Streamlit UI.
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def check_environment():
    """Check if required environment variables are set."""
    required_vars = ['OPENAI_API_KEY', 'OPENWEATHER_API_KEY']
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        print(f"❌ Missing required environment variables: {', '.join(missing_vars)}")
        print("Please set these variables in your .env file")
        return False
    
    print("✅ Environment variables configured")
    return True

def demo_weather_functionality():
    """Demonstrate weather service functionality."""
    print("\n🌤️ Testing Weather Service...")
    
    try:
        from weather_service import WeatherService
        
        weather_service = WeatherService()
        
        # Test weather for a few cities
        cities = ["London", "New York", "Tokyo"]
        
        for city in cities:
            try:
                weather_data = weather_service.get_current_weather(city)
                print(f"✅ {city}: {weather_data['temperature']}°C, {weather_data['description']}")
            except Exception as e:
                print(f"❌ {city}: Error - {str(e)}")
                
    except Exception as e:
        print(f"❌ Weather service error: {str(e)}")

def demo_pdf_processing():
    """Demonstrate PDF processing functionality."""
    print("\n📚 Testing PDF Processing...")
    
    try:
        from pdf_processor import PDFProcessor
        
        processor = PDFProcessor(chunk_size=200, chunk_overlap=50)
        
        # Create a sample text to process
        sample_text = """
        This is a sample document about artificial intelligence and machine learning.
        It contains information about neural networks, deep learning, and natural language processing.
        The document discusses various applications of AI in modern technology.
        Machine learning algorithms are used to process large amounts of data.
        Deep learning models can achieve state-of-the-art performance in many tasks.
        """
        
        # Process the text
        documents = processor.chunk_text(sample_text)
        
        print(f"✅ Created {len(documents)} text chunks")
        
        # Get summary
        summary = processor.get_document_summary(documents)
        print(f"✅ Document summary: {summary['total_chunks']} chunks, {summary['total_characters']} characters")
        
    except Exception as e:
        print(f"❌ PDF processing error: {str(e)}")

def demo_vector_store():
    """Demonstrate vector store functionality."""
    print("\n🔍 Testing Vector Store...")
    
    try:
        from vector_store import VectorStore
        
        vector_store = VectorStore()
        
        # Get collection info
        info = vector_store.get_collection_info()
        print(f"✅ Vector store initialized: {info['name']}")
        print(f"✅ Vector dimension: {info['vector_size']}")
        
    except Exception as e:
        print(f"❌ Vector store error: {str(e)}")

def demo_llm_service():
    """Demonstrate LLM service functionality."""
    print("\n🤖 Testing LLM Service...")
    
    try:
        from llm_service import LLMService
        
        llm_service = LLMService()
        
        # Test intent classification
        test_queries = [
            "What's the weather like in Paris?",
            "What does the document say about machine learning?",
            "How are you today?"
        ]
        
        for query in test_queries:
            try:
                intent = llm_service.classify_intent(query)
                print(f"✅ Query: '{query[:30]}...' → Intent: {intent.get('intent', 'unknown')}")
            except Exception as e:
                print(f"❌ Intent classification error: {str(e)}")
                
    except Exception as e:
        print(f"❌ LLM service error: {str(e)}")

def demo_full_pipeline():
    """Demonstrate the full AI pipeline."""
    print("\n🔄 Testing Full AI Pipeline...")
    
    try:
        from ai_pipeline import AIPipeline
        
        pipeline = AIPipeline()
        
        # Test weather query
        print("Testing weather query...")
        weather_result = pipeline.process_query("What's the weather like in London?")
        print(f"✅ Weather response: {weather_result.get('response', 'No response')[:100]}...")
        
        # Test document query (should fall back to default since no docs loaded)
        print("Testing document query...")
        doc_result = pipeline.process_query("What does the document say about AI?")
        print(f"✅ Document response: {doc_result.get('response', 'No response')[:100]}...")
        
        # Get pipeline info
        info = pipeline.get_pipeline_info()
        print(f"✅ Pipeline info: {info['pipeline']}")
        
    except Exception as e:
        print(f"❌ Pipeline error: {str(e)}")

def main():
    """Main demonstration function."""
    print("🚀 AI Pipeline Demonstration")
    print("=" * 50)
    
    # Check environment
    if not check_environment():
        print("\nPlease configure your environment variables and try again.")
        return
    
    # Run demonstrations
    try:
        demo_weather_functionality()
        demo_pdf_processing()
        demo_vector_store()
        demo_llm_service()
        demo_full_pipeline()
        
        print("\n🎉 All demonstrations completed!")
        print("\nTo run the full application:")
        print("  streamlit run streamlit_app.py")
        
    except KeyboardInterrupt:
        print("\n\n⏹️ Demonstration interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")

if __name__ == "__main__":
    main()
