from functools import lru_cache
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import threading

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, ConfigDict, Field, field_validator
import uvicorn

from src.chat_store import ChatStore
from src.helper import (
    download_hugging_face_embeddings,
    generate_response,
    search_query,
)

load_dotenv()

logger = logging.getLogger(__name__)

MAX_QUESTION_LEN = 1000
SESSION_MAX_AGE_SECONDS = 30 * 24 * 3600  # 30 days
SESSION_COOKIE_NAME = "mc_session"


def _load_or_create_session_secret() -> bytes:
    env_secret = (os.getenv("SESSION_SECRET") or "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    secret_file = Path(os.getenv("CHAT_DB_PATH", "data/chat_history.db")).parent / ".session_secret"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if stored:
            return stored.encode("utf-8")
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated.encode("utf-8")


_SESSION_SECRET = _load_or_create_session_secret()
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "true").lower() == "true"

app = FastAPI(
    title="Medical RAG Chatbot",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)
app.mount("/static", StaticFiles(directory="static"), name="static")

_jinja_env = Environment(
    loader=FileSystemLoader("templates"),
    autoescape=select_autoescape(["html", "htm", "xml"], default_for_string=True, default=True),
)
templates = Jinja2Templates(env=_jinja_env)

chat_store = ChatStore()
_embeddings_lock = threading.Lock()


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LEN,
        description="Medical question to answer",
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional conversation ID to continue",
    )
    prior_topic: str | None = Field(
        default=None,
        max_length=200,
        description="Optional caller-scoped follow-up topic",
    )

    @field_validator("question")
    @classmethod
    def validate_question_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank or whitespace-only")
        return cleaned

    @field_validator("prior_topic")
    @classmethod
    def validate_prior_topic(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatResponse(BaseModel):
    question: str
    response: str
    conversation_id: str | None = None
    title: str | None = None


@lru_cache(maxsize=1)
def _load_embeddings_cached():
    return download_hugging_face_embeddings()


def get_embeddings():
    """Thread-safe lazy loader for HuggingFace embeddings."""
    with _embeddings_lock:
        return _load_embeddings_cached()


def _sign_session_id(session_id: str) -> str:
    sig = hmac.new(_SESSION_SECRET, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{session_id}.{sig}"


def _verify_session_cookie(cookie_val: str | None) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    session_id, sig = cookie_val.rsplit(".", 1)
    expected = hmac.new(_SESSION_SECRET, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
    if hmac.compare_digest(sig, expected):
        return session_id
    return None


def _csrf_for_session(session_id: str) -> str:
    return hmac.new(_SESSION_SECRET, f"csrf:{session_id}".encode("utf-8"), hashlib.sha256).hexdigest()


def _get_or_create_session(request: Request) -> tuple[str, bool]:
    existing = _verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    if existing:
        return existing, False
    return secrets.token_urlsafe(32), True


def _require_csrf(request: Request, session_id: str, is_new: bool, token: str | None) -> None:
    sec_fetch_site = request.headers.get("sec-fetch-site")
    if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
        raise HTTPException(status_code=403, detail="Cross-site request blocked.")
    expected = _csrf_for_session(session_id)
    if is_new or not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")


def _set_session_cookie(response, request: Request, session_id: str) -> None:
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=_sign_session_id(session_id),
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=SESSION_MAX_AGE_SECONDS,
    )


def _normalize_question(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    if len(cleaned) > MAX_QUESTION_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"Question exceeds {MAX_QUESTION_LEN} characters.",
        )
    return cleaned


def answer_question(question: str, prior_topic: str | None = None) -> tuple[str, str]:
    """Resolve follow-up context, retrieve top-k docs, and generate an answer."""
    cleaned_question = _normalize_question(question)

    if len(cleaned_question.split()) < 5 and prior_topic:
        safe_topic = prior_topic.strip()[:200]
        query = f"{cleaned_question} (related topic: {safe_topic})"
        next_topic = safe_topic
    else:
        query = cleaned_question
        next_topic = cleaned_question[:200]

    try:
        results = search_query(query, get_embeddings())
        answer = generate_response(query, results)
        return answer, next_topic
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Model request timed out.") from exc
    except RuntimeError as exc:
        logger.error("RAG pipeline runtime error: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Service temporarily unavailable.") from exc


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith(("/docs", "/redoc")):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data:; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "form-action 'self'; "
            "frame-ancestors 'none'"
        )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    sanitized = [
        {"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": sanitized})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled request error on %s: %s", request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred while processing your request."},
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request, chat: str | None = None):
    session_id, is_new = _get_or_create_session(request)
    conversations = chat_store.list_conversations(session_id)

    active_conv = None
    if chat:
        active_conv = chat_store.get_conversation(session_id, chat)
    elif conversations:
        active_conv = chat_store.get_conversation(session_id, conversations[0]["id"])

    messages = active_conv["messages"] if active_conv else []
    active_conversation_id = active_conv["id"] if active_conv else ""
    active_title = active_conv["title"] if active_conv else "New Chat"

    response = templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "conversations": conversations,
            "active_conversation_id": active_conversation_id,
            "active_title": active_title,
            "messages": messages,
            "csrf_token": _csrf_for_session(session_id),
            "error_message": None,
        },
    )
    if is_new:
        _set_session_cookie(response, request, session_id)
    return response


@app.post("/", response_class=HTMLResponse)
async def ask_question(
    request: Request,
    question: str = Form(..., min_length=1, max_length=MAX_QUESTION_LEN),
    conversation_id: str = Form(default=""),
    csrf_token: str = Form(default=""),
):
    session_id, is_new = _get_or_create_session(request)
    _require_csrf(request, session_id, is_new, csrf_token)

    cleaned_question = _normalize_question(question)
    active_conv = chat_store.get_conversation(session_id, conversation_id) if conversation_id else None
    prior_topic = active_conv["last_topic"] if active_conv else ""

    error_message = None
    try:
        answer, next_topic = await run_in_threadpool(answer_question, cleaned_question, prior_topic)
        saved = chat_store.append_turn(
            session_id=session_id,
            conversation_id=active_conv["id"] if active_conv else None,
            question=cleaned_question,
            answer=answer,
            next_topic=next_topic,
        )
        conversation_id = saved["conversation_id"]
    except HTTPException as exc:
        error_message = exc.detail

    conversations = chat_store.list_conversations(session_id)
    current_conv = chat_store.get_conversation(session_id, conversation_id) if conversation_id else None

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "conversations": conversations,
            "active_conversation_id": current_conv["id"] if current_conv else "",
            "active_title": current_conv["title"] if current_conv else "New Chat",
            "messages": current_conv["messages"] if current_conv else [],
            "csrf_token": _csrf_for_session(session_id),
            "error_message": error_message,
        },
        status_code=503 if error_message else 200,
    )


@app.get("/api/conversations")
async def list_conversations(request: Request):
    session_id, is_new = _get_or_create_session(request)
    conversations = chat_store.list_conversations(session_id)
    response = JSONResponse({"conversations": conversations})
    if is_new:
        _set_session_cookie(response, request, session_id)
    return response


@app.post("/api/conversations")
async def create_conversation(request: Request):
    session_id, is_new = _get_or_create_session(request)
    _require_csrf(request, session_id, is_new, request.headers.get("x-csrf-token"))
    conv = chat_store.create_conversation(session_id)
    return {"conversation": conv}


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(request: Request, conversation_id: str):
    session_id = _verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    if not session_id:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    conv = chat_store.get_conversation(session_id, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conv}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(request: Request, conversation_id: str):
    session_id, is_new = _get_or_create_session(request)
    _require_csrf(request, session_id, is_new, request.headers.get("x-csrf-token"))
    deleted = chat_store.delete_conversation(session_id, conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "id": conversation_id}


@app.post("/api/chat", response_model=ChatResponse)
async def chat_api(request: Request, payload: ChatRequest):
    session_id = _verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    prior_topic = payload.prior_topic
    active_conv = None

    if session_id:
        if payload.conversation_id:
            active_conv = chat_store.get_conversation(session_id, payload.conversation_id)
        if active_conv and not prior_topic:
            prior_topic = active_conv["last_topic"]

    answer, next_topic = await run_in_threadpool(answer_question, payload.question, prior_topic)

    if session_id:
        saved = chat_store.append_turn(
            session_id=session_id,
            conversation_id=active_conv["id"] if active_conv else None,
            question=payload.question,
            answer=answer,
            next_topic=next_topic,
        )
        return ChatResponse(
            question=payload.question,
            response=answer,
            conversation_id=saved["conversation_id"],
            title=saved["title"],
        )

    return ChatResponse(question=payload.question, response=answer)


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("APP_RELOAD", "false").lower() == "true",
    )
