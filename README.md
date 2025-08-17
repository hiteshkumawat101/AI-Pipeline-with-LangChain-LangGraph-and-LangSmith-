# AI Pipeline with LangChain, LangGraph, and LangSmith

A comprehensive AI pipeline that demonstrates the integration of LangChain, LangGraph, and LangSmith to create an intelligent system capable of handling weather queries and document-based questions using RAG (Retrieval-Augmented Generation).

## 🚀 Features

- **🌤️ Real-time Weather Data**: Fetch current weather information using OpenWeatherMap API
- **📚 PDF Document Processing**: Extract and process text from PDF documents
- **🔍 Intelligent Intent Classification**: Automatically determine if queries are weather-related or document-related
- **🧠 RAG Implementation**: Store document embeddings in Qdrant vector database for semantic search
- **🤖 LLM Integration**: Use OpenAI's language models for natural language processing
- **🔄 LangGraph Workflow**: Orchestrate the entire pipeline using LangGraph's state management
- **📊 LangSmith Integration**: Monitor and evaluate LLM performance with comprehensive evaluation metrics
- **💬 Streamlit UI**: Beautiful web interface for easy interaction
- **🧪 Comprehensive Testing**: Unit tests for all components including LangSmith integration

## 🏗️ Architecture

The pipeline consists of several interconnected components:

```
User Query → Intent Classification → Routing → Processing → Response Generation
                ↓
        [Weather API] or [Document RAG]
                ↓
        LLM Processing → Final Response
```

### Core Components

1. **WeatherService**: Handles OpenWeatherMap API calls
2. **PDFProcessor**: Extracts and chunks text from PDF documents
3. **VectorStore**: Manages document embeddings in Qdrant
4. **LLMService**: Interfaces with OpenAI language models
5. **AIPipeline**: Orchestrates the entire workflow using LangGraph

## 📋 Prerequisites

- Python 3.8+
- OpenAI API key
- OpenWeatherMap API key
- Qdrant vector database (local or cloud)
- LangSmith API key (optional, for monitoring)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ML-Assign
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   # Copy the example environment file
   cp env_example.txt .env
   
   # Edit .env with your API keys
   OPENAI_API_KEY=your_openai_api_key_here
   OPENWEATHER_API_KEY=your_openweather_api_key_here
   LANGSMITH_API_KEY=your_langsmith_api_key_here  # Optional
   LANGSMITH_PROJECT=your_project_name_here       # Optional
   QDRANT_HOST=localhost
   QDRANT_PORT=6333
   ```

4. **Start Qdrant (if using local instance)**
   ```bash
   # Using Docker
   docker run -p 6333:6333 qdrant/qdrant
   
   # Or download from https://qdrant.tech/documentation/quick-start/
   ```

## 🚀 Usage

### Running the Streamlit Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser with a chat interface where you can:
- Ask weather-related questions
- Upload PDF documents and ask questions about them
- View pipeline information and processing details

### Using the Pipeline Programmatically

```python
from ai_pipeline import AIPipeline

# Initialize the pipeline
pipeline = AIPipeline()

# Process a weather query
result = pipeline.process_query("What's the weather like in London?")
print(result["response"])

# Add documents for RAG
result = pipeline.add_documents("path/to/document.pdf")

# Ask questions about documents
result = pipeline.process_query("What does the document say about AI?")
print(result["response"])
```

### Example Queries

**Weather Queries:**
- "What's the weather like in New York?"
- "How's the weather in Tokyo today?"
- "Tell me about the weather in Paris"

**Document Queries:**
- "What does the document say about machine learning?"
- "Can you summarize the main points?"
- "Explain the key concepts mentioned"

## 🧪 Testing

Run the test suite to ensure all components work correctly:

```bash
# Run all tests
pytest test_ai_pipeline.py -v

# Run specific test classes
pytest test_ai_pipeline.py::TestWeatherService -v
pytest test_ai_pipeline.py::TestAIPipeline -v

# Run with coverage
pytest test_ai_pipeline.py --cov=. --cov-report=html
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for LLM access | Yes |
| `OPENWEATHER_API_KEY` | OpenWeatherMap API key | Yes |
| `LANGSMITH_API_KEY` | LangSmith API key for monitoring | No |
| `LANGSMITH_PROJECT` | LangSmith project name | No |
| `QDRANT_HOST` | Qdrant server host | No (default: localhost) |
| `QDRANT_PORT` | Qdrant server port | No (default: 6333) |

### Customization

You can customize various aspects of the pipeline:

```python
# Custom chunk sizes for PDF processing
pdf_processor = PDFProcessor(chunk_size=1500, chunk_overlap=300)

# Different LLM models
llm_service = LLMService(model="gpt-4", temperature=0.5)

# Custom vector store configuration
vector_store = VectorStore()
```

## 📊 Monitoring with LangSmith

LangSmith provides comprehensive monitoring and evaluation of your AI pipeline:

### Features
- **Response Evaluation**: Automatic evaluation of LLM responses based on relevance, accuracy, completeness, and clarity
- **Performance Monitoring**: Track response quality and identify areas for improvement
- **Run Tracking**: Monitor individual pipeline executions with detailed metadata
- **Project Organization**: Organize evaluations by project for better analysis

### Setup
1. Set your LangSmith API key in the environment:
   ```bash
   LANGSMITH_API_KEY=your_langsmith_api_key_here
   LANGSMITH_PROJECT=your_project_name_here
   ```

2. The pipeline automatically evaluates responses when LangSmith is configured

3. View evaluation results in the Streamlit UI under "🔍 LangSmith Evaluation"

4. Access detailed runs in the LangSmith dashboard using the provided URLs

### Evaluation Criteria
- **Relevance**: How well the response addresses the user's question
- **Accuracy**: Factual correctness of the information provided
- **Completeness**: Whether the response fully answers the question
- **Clarity**: How understandable and well-structured the response is

### Example Evaluation Output
```json
{
  "evaluated": true,
  "question": "What's the weather like in London?",
  "response": "It's currently sunny in London with a temperature of 22°C...",
  "context": ["Weather data: sunny, 22°C, London"],
  "evaluation_criteria": {
    "relevance": "How relevant is the response to the question?",
    "accuracy": "How accurate is the information provided?",
    "completeness": "Does the response fully address the question?",
    "clarity": "Is the response clear and understandable?"
  },
  "langsmith_project": "ai-pipeline-demo",
  "langsmith_run_id": "uuid-here",
  "langsmith_url": "https://smith.langchain.com/runs/uuid-here"
}
```

## ��️ Project Structure

```
ML-Assign/
├── ai_pipeline.py          # Main pipeline orchestration
├── weather_service.py      # Weather API integration
├── pdf_processor.py        # PDF processing and chunking
├── vector_store.py         # Vector database operations
├── llm_service.py          # LLM integration
├── config.py               # Configuration management
├── streamlit_app.py        # Web interface
├── test_ai_pipeline.py     # Test suite
├── requirements.txt         # Dependencies
├── .env         # Environment variables template
└── README.md               # This file
```

## 🔍 How It Works

### 1. Intent Classification
The pipeline uses an LLM to classify user queries as either weather-related or document-related.

### 2. Routing
Based on the classification, queries are routed to appropriate processing nodes:
- Weather queries → OpenWeatherMap API
- Document queries → Vector database search

### 3. Processing
- **Weather**: Fetch real-time data and format it
- **Documents**: Search for relevant context using semantic similarity

### 4. Response Generation
An LLM generates natural language responses based on the retrieved information.

### 5. Vector Storage
Document chunks are embedded and stored in Qdrant for future retrieval.

## 🚀 Deployment

### Local Development
```bash
# Install in development mode
pip install -e .

# Run with auto-reload
streamlit run streamlit_app.py --server.runOnSave true
```

### Production Deployment
```bash
# Build Docker image
docker build -t ai-pipeline .

# Run container
docker run -p 8501:8501 ai-pipeline
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the LLM framework
- [LangGraph](https://langchain.com/langgraph) for workflow orchestration
- [LangSmith](https://smith.langchain.com/) for monitoring and evaluation
- [Qdrant](https://qdrant.tech/) for vector database
- [OpenAI](https://openai.com/) for language models
- [OpenWeatherMap](https://openweathermap.org/) for weather data

## 📞 Support

For questions or issues:
1. Check the documentation
2. Review existing issues
3. Create a new issue with detailed information

---

**Note**: This is a demonstration project showcasing AI pipeline integration. For production use, ensure proper error handling, security measures, and scalability considerations.
