# Medical RAG Chatbot

A Medical AI Chatbot built using FastAPI, LangChain concepts, Pinecone Vector Database, HuggingFace Embeddings, and DeepSeek LLM API.

## Features

- Medical question answering
- PDF-based knowledge retrieval
- Semantic search using vector embeddings
- Conversational chatbot UI
- Retrieval-Augmented Generation (RAG)
- Pinecone vector database integration
- DeepSeek API integration

---

## Tech Stack

- Python
- FastAPI & Uvicorn
- Pinecone
- HuggingFace Embeddings
- DeepSeek API
- LangChain
- HTML/CSS

---

## Project Architecture

```text
User Question
↓
Embedding Generation
↓
Pinecone Semantic Search
↓
Relevant Context Retrieval
↓
LLM Response Generation
↓
Chatbot Response
```

---

## Dataset

Place your medical PDF inside the `data/` folder before running the project.

---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/Manoj-Sasanala/Medical-chatbot
cd Medical-chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows:**
```bash
.\venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Setup Environment Variables

Copy `.env.example` to `.env` in the root directory and add your API keys:

```bash
cp .env.example .env
```

```env
PINECONE_API_KEY=your_key
DEEPSEEK_API_KEY=your_key
```

### 6. Run Project

```bash
uvicorn app:app --reload
```
*(Or run `python app.py` — the server starts at `http://127.0.0.1:8000`, with interactive API docs at `/docs`.)*

### 7. Run Tests

```bash
python -m unittest tests/test_app.py -v
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check (`{"status": "ok"}`) |
| `GET` | `/` | Renders the chat web UI |
| `POST` | `/` | Submits a question via form and renders updated chat history |
| `POST` | `/api/chat` | JSON endpoint with Pydantic validation (`{"question": "..."}`) |

---

## Project Structure

```text
Medical-chatbot/
├── app.py              # FastAPI web application, UI routes, and /api/chat
├── src/
│   └── helper.py       # PDF loading (500-token chunking), embeddings, Pinecone, DeepSeek
├── tests/
│   └── test_app.py     # Unit tests for FastAPI routes and Pydantic validation
├── templates/
│   └── index.html      # Chat UI template
├── static/             # Static assets
├── Dockerfile          # Container image for deployment (port 7860)
├── .env.example        # Environment variable template
└── requirements.txt    # Python dependencies
```