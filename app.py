from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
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


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Medical question to answer")


class ChatResponse(BaseModel):
    question: str
    response: str


@lru_cache(maxsize=1)
def get_embeddings():
    """Load and cache the HuggingFace embeddings model on first use."""
    return download_hugging_face_embeddings()


def answer_question(question: str) -> str:
    """Resolve follow-up context, retrieve top-k docs, and generate an answer."""
    global last_topic

    if len(question.split()) < 5 and last_topic:
        query = f"{question} about {last_topic}"
    else:
        query = question
        last_topic = question

    results = search_query(query, get_embeddings())
    return generate_response(query, results)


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
    response = answer_question(question)
    chat_history.append({
        "question": question,
        "response": response,
    })

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"chat_history": chat_history},
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat_api(payload: ChatRequest):
    response = answer_question(payload.question)
    return ChatResponse(question=payload.question, response=response)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
