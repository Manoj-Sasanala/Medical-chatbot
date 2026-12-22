# Medical RAG Chatbot

[![CI](https://github.com/Manoj-Sasanala/Medical-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Manoj-Sasanala/Medical-chatbot/actions/workflows/ci.yml)

A Medical AI Chatbot built using FastAPI, LangChain concepts, Pinecone Vector Database, HuggingFace Embeddings, and DeepSeek LLM API.

## Features

- Medical question answering
- PDF-based knowledge retrieval
- Semantic search using vector embeddings
- Conversational chatbot UI with persistent ChatGPT-style sidebar
- Saved per-session chat history (SQLite) with create/switch/delete support
- Retrieval-Augmented Generation (RAG)
- Pinecone vector database integration
- DeepSeek API integration
- Security hardening (signed `HttpOnly` sessions, CSRF protection, strict CSP, prompt-delimiter framing, non-root Docker)

---

## Tech Stack

- Python
- FastAPI & Uvicorn
- Pinecone
- HuggingFace Embeddings
- DeepSeek API
- LangChain
- SQLite (persistent chat history)
- HTML/CSS/JavaScript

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
| `GET` | `/` | Renders the chat web UI with saved conversation sidebar |
| `POST` | `/` | Submits a question via CSRF-protected form and persists the turn |
| `POST` | `/api/chat` | JSON endpoint with Pydantic validation (`question`, optional `conversation_id` / `prior_topic`) |
| `GET` | `/api/conversations` | Lists saved conversations for the current session |
| `POST` | `/api/conversations` | Creates a new blank conversation (CSRF-protected) |
| `GET` | `/api/conversations/{id}` | Loads messages for a saved conversation owned by the session |
| `DELETE` | `/api/conversations/{id}` | Deletes a saved conversation (CSRF-protected) |

---

## Project Structure

```text
Medical-chatbot/
├── app.py              # FastAPI app, session/CSRF/CSP middleware, UI & API routes
├── src/
│   ├── helper.py       # Hardened PDF loading (500-token chunking), embeddings, Pinecone, DeepSeek
│   └── chat_store.py   # Thread-safe SQLite store for per-session conversations
├── tests/
│   └── test_app.py     # Unit tests for security controls, routes, and chat history CRUD
├── templates/
│   └── index.html      # ChatGPT-style sidebar and chat UI template
├── static/
│   ├── styles.css      # External stylesheet (CSP-compliant)
│   └── app.js          # Sidebar, chat switching, delete & fetch handling (CSP-compliant)
├── .github/workflows/
│   └── ci.yml          # GitHub Actions CI running unit tests on push and PR
├── Dockerfile          # Hardened non-root container image (port 7860)
├── .dockerignore       # Build-context exclusions
├── .env.example        # Environment variable template
└── requirements.txt    # Python dependencies
```