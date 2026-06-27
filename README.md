# Plata AI Document Pipeline 🚀

Production-ready, asynchronous RAG (Retrieval-Augmented Generation) & OCR pipeline built with FastAPI and LangChain for automated business document analysis.

## Key Features 🛠️
- **FastAPI Backend:** High-performance asynchronous API endpoints for document processing and AI queries.
- **Advanced OCR Engine:** Seamless optical character recognition supporting English & Russian using EasyOCR.
- **Local Vector Database:** On-premise vectorization and semantic search via ChromaDB using HuggingFace embeddings (`all-MiniLM-L6-v2`).
- **Flexible LLM Selector:** Abstracted model-switching architecture supporting both commercial APIs (OpenAI/Claude) and open-source models (Llama 3 via Groq/Mock routing).

## Project Structure 📂
- `main.py` - Core web server and API routing.
- `config.py` - Environment configuration and secure credential management.
- `ocr_engine.py` - Text extraction and pre-processing layer.
- `rag_pipeline.py` - Text splitting, embedding generation, and ChromaDB integration.
- `llm_selector.py` - Extensible factory method for commercial/OSS model orchestration.

## Getting Started 💻

1. Clone the repository and install dependencies:
```bash
pip install fastapi uvicorn python-dotenv easyocr torch torchvision pillow langchain-community langchain-chroma sentence-transformers langchain-groq
```

2. Run the application locally:
```bash
python main.py
```

3. Open interactive Swagger UI documentation in your browser:
`http://localhost:8000/docs`
