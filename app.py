from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn

from src.helper import (
    download_hugging_face_embeddings,
    search_query,
    generate_response,
)

load_dotenv()

app = FastAPI(title="Medical RAG Chatbot")
templates = Jinja2Templates(directory="templates")

chat_history = []
last_topic = ""


@lru_cache(maxsize=1)
def get_embeddings():
    """Load and cache the HuggingFace embeddings model on first use."""
    return download_hugging_face_embeddings()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"chat_history": chat_history},
    )


@app.post("/", response_class=HTMLResponse)
async def ask_question(request: Request, question: str = Form(...)):
    global last_topic

    # Simple memory improvement
    if len(question.split()) < 5 and last_topic:
        query = f"{question} about {last_topic}"
    else:
        query = question
        last_topic = question

    results = search_query(query, get_embeddings())
    response = generate_response(query, results)

    chat_history.append({
        "question": question,
        "response": response,
    })

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"chat_history": chat_history},
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
