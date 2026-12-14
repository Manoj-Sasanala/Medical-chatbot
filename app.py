from collections import OrderedDict, deque
from functools import lru_cache
import hashlib
import hmac
import logging
import os
import secrets
import threading
import time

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

from src.helper import (
    download_hugging_face_embeddings,
    generate_response,
    search_query,
)

load_dotenv()

logger = logging.getLogger(__name__)

MAX_QUESTION_LEN = 1000
MAX_SESSIONS = 1000
MAX_HISTORY_PER_SESSION = 20
SESSION_TTL_SECONDS = 3600
SESSION_COOKIE_NAME = "mc_session"

# Ephemeral fallback secret for local dev when SESSION_SECRET is unset
_SESSION_SECRET = (os.getenv("SESSION_SECRET") or secrets.token_hex(32)).encode("utf-8")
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

_sessions_lock = threading.Lock()
_sessions: OrderedDict[str, dict] = OrderedDict()
_embeddings_lock = threading.Lock()


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LEN,
        description="Medical question to answer",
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


def _get_or_create_session(request: Request) -> tuple[str, dict, bool]:
    """Return (session_id, session_dict, is_new) with bounded LRU+TTL eviction."""
    now = time.monotonic()
    raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    session_id = _verify_session_cookie(raw_cookie)

    with _sessions_lock:
        expired = [k for k, v in _sessions.items() if now - v["updated_at"] > SESSION_TTL_SECONDS]
        for k in expired:
            _sessions.pop(k, None)

        if session_id and session_id in _sessions:
            _sessions.move_to_end(session_id)
            session = _sessions[session_id]
            session["updated_at"] = now
            return session_id, session, False

        new_id = secrets.token_urlsafe(32)
        session = {
            "history": deque(maxlen=MAX_HISTORY_PER_SESSION),
            "last_topic": "",
            "csrf_token": secrets.token_urlsafe(32),
            "updated_at": now,
        }
        _sessions[new_id] = session
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return new_id, session, True


def _set_session_cookie(response, request: Request, session_id: str) -> None:
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=_sign_session_id(session_id),
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=SESSION_TTL_SECONDS,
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
async def home(request: Request):
    session_id, session, is_new = _get_or_create_session(request)
    with _sessions_lock:
        history_snapshot = list(session["history"])
        csrf_token = session["csrf_token"]

    response = templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "chat_history": history_snapshot,
            "csrf_token": csrf_token,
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
    csrf_token: str = Form(default=""),
):
    sec_fetch_site = request.headers.get("sec-fetch-site")
    if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
        raise HTTPException(status_code=403, detail="Cross-site request blocked.")

    session_id, session, is_new = _get_or_create_session(request)
    with _sessions_lock:
        expected_csrf = session["csrf_token"]
        prior_topic = session["last_topic"]

    if is_new or not csrf_token or not hmac.compare_digest(csrf_token, expected_csrf):
        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")

    cleaned_question = _normalize_question(question)
    error_message = None
    try:
        answer, next_topic = await run_in_threadpool(answer_question, cleaned_question, prior_topic)
        with _sessions_lock:
            session["last_topic"] = next_topic
            session["history"].append({"question": cleaned_question, "response": answer})
    except HTTPException as exc:
        error_message = exc.detail

    with _sessions_lock:
        history_snapshot = list(session["history"])
        current_csrf = session["csrf_token"]

    status_code = 503 if error_message else 200
    response = templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "chat_history": history_snapshot,
            "csrf_token": current_csrf,
            "error_message": error_message,
        },
        status_code=status_code,
    )
    return response


@app.post("/api/chat", response_model=ChatResponse)
async def chat_api(payload: ChatRequest):
    answer, _ = await run_in_threadpool(answer_question, payload.question, payload.prior_topic)
    return ChatResponse(question=payload.question, response=answer)


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("APP_RELOAD", "false").lower() == "true",
    )
