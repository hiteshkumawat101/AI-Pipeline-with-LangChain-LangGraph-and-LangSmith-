#!/usr/bin/env python3
"""
Demo script showcasing LangSmith integration in the AI Pipeline.
This script demonstrates how LangSmith evaluates LLM responses.
"""

import os
from llm_service import LLMService
from config import Config

def demo_langsmith_integration():
    """Demonstrate LangSmith integration features."""
    print("🚀 LangSmith Integration Demo")
    print("=" * 50)
    
    # Initialize LLM service
    try:
        llm_service = LLMService()
        print("✅ LLM Service initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize LLM Service: {e}")
        return
    
    # Check LangSmith status
    print("\n📊 LangSmith Status:")
    status = llm_service.get_langsmith_status()
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    # Demo response evaluation
    print("\n🔍 Response Evaluation Demo:")
    
    # Example 1: Weather query
    weather_question = "What's the weather like in London?"
    weather_response = "It's currently sunny in London with a temperature of 22°C and light winds."
    weather_context = ["Weather data: sunny, 22°C, London, light winds"]
    
    print(f"\nQuestion: {weather_question}")
    print(f"Response: {weather_response}")
    print(f"Context: {weather_context}")
    
    evaluation = llm_service.evaluate_response(
        question=weather_question,
        response=weather_response,
        context=weather_context
    )
    
    print(f"\nEvaluation Result:")
    print(f"  Evaluated: {evaluation.get('evaluated')}")
    if evaluation.get('evaluated'):
        print(f"  Project: {evaluation.get('langsmith_project')}")
        if evaluation.get('langsmith_run_id'):
            print(f"  Run ID: {evaluation.get('langsmith_run_id')}")
            print(f"  LangSmith URL: {evaluation.get('langsmith_url')}")
    else:
        print(f"  Reason: {evaluation.get('reason')}")
    
    # Example 2: Document query
    doc_question = "What does the document say about machine learning?"
    doc_response = "The document explains that machine learning is a subset of artificial intelligence that enables computers to learn from data without explicit programming."
    doc_context = ["Document excerpt: Machine learning is a subset of AI..."]
    
    print(f"\nQuestion: {doc_question}")
    print(f"Response: {doc_response}")
    print(f"Context: {doc_context}")
    
    evaluation = llm_service.evaluate_response(
        question=doc_question,
        response=doc_response,
        context=doc_context
    )
    
    print(f"\nEvaluation Result:")
    print(f"  Evaluated: {evaluation.get('evaluated')}")
    if evaluation.get('evaluated'):
        print(f"  Project: {evaluation.get('langsmith_project')}")
        if evaluation.get('langsmith_run_id'):
            print(f"  Run ID: {evaluation.get('langsmith_run_id')}")
            print(f"  LangSmith URL: {evaluation.get('langsmith_url')}")
    else:
        print(f"  Reason: {evaluation.get('reason')}")
    
    print("\n" + "=" * 50)
    print("🎉 Demo completed!")
    
    if not status.get('configured'):
        print("\n💡 To enable full LangSmith functionality:")
        print("1. Get your LangSmith API key from https://smith.langchain.com/")
        print("2. Add to your .env file:")
        print("   LANGSMITH_API_KEY=your_api_key_here")
        print("   LANGSMITH_PROJECT=your_project_name_here")

if __name__ == "__main__":
    demo_langsmith_integration()
