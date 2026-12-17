from __future__ import annotations





import asyncio

import json

import re

import secrets

import sqlite3

import subprocess

import sys
import urllib.error
import urllib.request
from urllib.parse import urlparse



from contextlib import asynccontextmanager

from pathlib import Path

from typing import Optional



from .logging_config import logger



from fastapi import (

    FastAPI,

    Depends,

    HTTPException,

    UploadFile,

    File,

    Header,

)

from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, EmailStr, Field

from starlette.concurrency import run_in_threadpool





# ============================================================

# PROJECT CONFIGURATION

# ============================================================



# Project root:

# D:\Internship\tender-document-qa



PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = PROJECT_ROOT / "backend" / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)



CLEANUP_SCRIPT = (

    PROJECT_ROOT

    / "src"

    / "pipeline"

    / "cleanup_expired_tenders.py"

)



# Import core only after startup cleanup has been considered.

core = None





# ============================================================

# FASTAPI STARTUP AND SHUTDOWN

# ============================================================



@asynccontextmanager

async def lifespan(app: FastAPI):

    """

    Check for expired tenders and clean them before the API

    starts accepting requests.

    """



    global core



    logger.info("TenderIQ backend startup initiated")

    logger.info("Project root: %s", PROJECT_ROOT)

    logger.info("Expired-tender cleanup script: %s", CLEANUP_SCRIPT)



    print("\n" + "=" * 70)

    print("TENDERIQ STARTUP: EXPIRED-TENDER CLEANUP")

    print("=" * 70)



    # --------------------------------------------------------

    # STEP 1: Verify that the cleanup script exists.

    # --------------------------------------------------------



    if not CLEANUP_SCRIPT.is_file():

        logger.critical("Cleanup script not found: %s", CLEANUP_SCRIPT)

        raise FileNotFoundError(

            f"Cleanup script not found: {CLEANUP_SCRIPT}"

        )



    print(f"Project root: {PROJECT_ROOT}")

    print(f"Cleanup script: {CLEANUP_SCRIPT}")



    # --------------------------------------------------------

    # STEP 2: Run a dry-run preview.

    # This must not modify the tender data.

    # --------------------------------------------------------



    print("\nStep 1: Checking expired tenders in dry-run mode...")



    try:

        preview = subprocess.run(

            [

                sys.executable,

                str(CLEANUP_SCRIPT),

                "--dry-run",

            ],

            cwd=str(PROJECT_ROOT),

            capture_output=True,

            text=True,

            check=True,

        )



    except subprocess.CalledProcessError as exc:

        logger.exception("Expired-tender cleanup dry-run failed")

        print("ERROR: Cleanup dry-run failed.")



        if exc.stdout:

            print(exc.stdout)



        if exc.stderr:

            print(exc.stderr)



        raise RuntimeError(

            "Backend startup stopped because the cleanup "

            "preview failed."

        ) from exc



    print(preview.stdout)



    if preview.stderr:

        print("Cleanup preview messages:")

        print(preview.stderr)



    # --------------------------------------------------------

    # STEP 3: Parse the actual output from the cleanup script.

    #

    # Expected output includes:

    # Total chunks before cleanup : 64

    # Expired tenders detected   : 0

    # --------------------------------------------------------



    expired_match = re.search(

        r"Expired tenders detected\s*:\s*(\d+)",

        preview.stdout,

        re.IGNORECASE,

    )



    total_chunks_match = re.search(

        r"(?:Total\s+)?Chunks before cleanup\s*:\s*(\d+)",

        preview.stdout,

        re.IGNORECASE,

    )



    # Fail safely if the script output has changed.

    if expired_match is None or total_chunks_match is None:

        raise RuntimeError(

            "Could not interpret the cleanup preview output. "

            "Actual cleanup was not started."

        )



    expired_tenders = int(expired_match.group(1))

    total_chunks = int(total_chunks_match.group(1))



    logger.info(

        "Cleanup preview completed: expired_tenders=%d, total_chunks=%d",

        expired_tenders,

        total_chunks,

    )

    print("\nCleanup preview summary:")

    print(f"Expired tenders detected: {expired_tenders}")

    print(f"Total chunks before cleanup: {total_chunks}")



    # --------------------------------------------------------

    # STEP 4: Decide whether cleanup is necessary.

    # --------------------------------------------------------



    if expired_tenders == 0:

        logger.info("No expired tenders found; cleanup not required")

        print(

            "\nNo expired tenders found. "

            "No cleanup is required."

        )



    elif total_chunks == 0:

        logger.warning("No chunks exist; actual expired-tender cleanup skipped")

        print(

            "\nWARNING: No chunks currently exist. "

            "Actual cleanup has been skipped."

        )



    else:

        # ----------------------------------------------------

        # STEP 5: Run the actual cleanup.

        # The cleanup script is responsible for identifying

        # expired tenders and updating the shared artifacts.

        # ----------------------------------------------------



        print(

            "\nStep 2: Running actual expired-tender cleanup..."

        )



        try:

            result = subprocess.run(

                [

                    sys.executable,

                    str(CLEANUP_SCRIPT),

                ],

                cwd=str(PROJECT_ROOT),

                capture_output=True,

                text=True,

                check=True,

            )



        except subprocess.CalledProcessError as exc:

            logger.exception("Actual expired-tender cleanup failed")

            print("ERROR: Actual cleanup failed.")



            if exc.stdout:

                print(exc.stdout)



            if exc.stderr:

                print(exc.stderr)



            raise RuntimeError(

                "Backend startup stopped because actual "

                "tender cleanup failed."

            ) from exc



        print(result.stdout)



        if result.stderr:

            print("Cleanup messages:")

            print(result.stderr)



        logger.info("Expired-tender cleanup completed successfully")

        print("Startup cleanup completed successfully.")



    # --------------------------------------------------------

    # STEP 6: Import core only after the cleanup decision.

    # Load the application core only after the ChromaDB-aware

    # expired-tender cleanup decision has completed.

    # --------------------------------------------------------



    logger.info("Loading TenderIQ core module")

    print("\nLoading TenderIQ core module...")



    from . import core as core_module



    core = core_module



    logger.info("TenderIQ core module loaded successfully")

    print("TenderIQ core module loaded successfully.")



    print("=" * 70)

    print("TENDERIQ BACKEND STARTING")

    print("=" * 70 + "\n")

    logger.info("TenderIQ backend startup completed; API is ready")



    # Create permanent chat-history tables in the existing users.db.

    init_chat_history_db()



    # FastAPI starts accepting requests after this point.

    yield



    # --------------------------------------------------------

    # STEP 7: Shutdown.

    # --------------------------------------------------------



    logger.info("TenderIQ backend shutting down")

    print("\nTenderIQ backend shutting down.")





# ============================================================

# FASTAPI APPLICATION

# ============================================================



app = FastAPI(

    title="TenderIQ API",

    version="1.0.0",

    lifespan=lifespan,

)





# ============================================================

# CORS CONFIGURATION

# ============================================================



app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://localhost:5173",

        "http://127.0.0.1:5173",

    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],

)





# ============================================================

# SESSION MANAGEMENT

# ============================================================



SESSIONS: dict[str, dict] = {}





# ============================================================

# REQUEST MODELS

# ============================================================



class SignupBody(BaseModel):

    name: str = Field(min_length=1, max_length=120)

    email: EmailStr

    password: str = Field(min_length=6, max_length=256)





class LoginBody(BaseModel):

    email: EmailStr

    password: str





class ConversationMessage(BaseModel):

    role: str = Field(pattern="^(user|assistant)$")

    content: str = Field(min_length=1, max_length=5000)





class RecipientBody(BaseModel):
    name: str = Field(default="", max_length=120)
    email: EmailStr


class ChatBody(BaseModel):

    question: str = Field(min_length=1, max_length=5000)

    tender_id: Optional[str] = Field(default=None, max_length=200)

    chat_id: Optional[int] = None

    conversation_history: list[ConversationMessage] = Field(default_factory=list, max_length=50)





# ============================================================

# AUTHENTICATION HELPERS

# ============================================================



def current_user(

    authorization: Optional[str] = Header(default=None),

):

    """Validate the bearer token and return the logged-in user."""



    if (

        not authorization

        or not authorization.startswith("Bearer ")

    ):

        raise HTTPException(

            status_code=401,

            detail="Please log in.",

        )



    token = authorization.removeprefix("Bearer ").strip()

    user = SESSIONS.get(token)



    if not user:

        logger.warning("Login failed: invalid credentials")

        raise HTTPException(

            status_code=401,

            detail="Session expired. Please log in again.",

        )



    return user





def public_user(user):

    """Return only public user information."""



    return {

        "id": user["id"],

        "name": user["name"],

        "email": user["email"],

    }





# ============================================================

# TENDER HELPERS

# ============================================================



def refresh_tenders():

    """Reload the tender list from the database."""



    if core is None:

        raise RuntimeError(

            "TenderIQ core module has not been initialized."

        )



    core.TENDERS = core.load_tenders_from_database()



    return core.TENDERS


def _is_specification_request(question: str) -> bool:
    """Return True only when the user requests the full specification document."""

    patterns = [
        r"\bspecification\s+document\b",
        r"\bspecifications?\b",
        r"\btechnical\s+specs?\b",
        r"\bshow\s+(?:me\s+)?(?:the\s+)?(?:full|complete|entire)\s+spec",
        r"\b(?:give|show|display|provide|fetch|read)\s+(?:me\s+)?(?:the\s+)?(?:full|complete|entire)\s+spec",
        r"\b(?:give|show|display|provide)\s+(?:me\s+)?information\s+about\s+(?:the\s+)?spec",
    ]

    return any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in patterns
    )


def _read_specification_text(tender_id: str) -> str:
    """Read extracted specification text for the selected GeM bid.

    Downloaded source PDFs live in data/specifications/<BID>/ and extracted
    text lives in data/processed/specifications/<BID>/.
    """
    safe_bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tender_id)).strip("._")
    if not safe_bid:
        return "The selected tender number is invalid."

    specifications_root = core.PROJECT_ROOT / "data" / "specifications" / safe_bid
    extracted_dir = core.PROJECT_ROOT / "data" / "processed" / "specifications" / safe_bid

    sections = []
    if extracted_dir.is_dir():
        for text_file in sorted(extracted_dir.rglob("*.txt")):
            try:
                document_text = text_file.read_text(encoding="utf-8").strip()
            except OSError:
                logger.exception("Could not read specification text: %s", text_file)
                continue
            if document_text:
                sections.append(f"Specification Document: {text_file.name}\n\n{document_text}")

    # Fallback: extract selectable text directly from the downloaded PDF.
    # This also helps when extraction has not yet been run or its output is stale.
    if not sections and specifications_root.is_dir():
        try:
            import fitz
            for pdf_file in sorted(specifications_root.rglob("*.pdf")):
                try:
                    with fitz.open(pdf_file) as document:
                        page_texts = [
                            f"--- Page {index} ---\n{page.get_text('text').strip()}"
                            for index, page in enumerate(document, start=1)
                            if page.get_text("text").strip()
                        ]
                    document_text = "\n\n".join(page_texts).strip()
                    if document_text:
                        sections.append(f"Specification Document: {pdf_file.name}\n\n{document_text}")
                except Exception:
                    logger.exception("Could not extract text from specification PDF: %s", pdf_file)
        except ImportError:
            logger.exception("PyMuPDF is required to read specification PDFs")

    if not sections:
        pdf_exists = any(specifications_root.rglob("*.pdf")) if specifications_root.is_dir() else False
        if pdf_exists:
            return ("The specification PDF was downloaded, but no selectable text was extracted. "
                    "This document may be scanned and require OCR. Check data/processed/specifications/" + safe_bid + ".")
        return ("No specification PDF was found for this tender. Check the upload logs for "
                "'Specification download summary' and verify that the GeM hyperlink was detected.")

    separator = "\n\n" + ("=" * 60) + "\n\n"
    return f"Specification Information\nTender Number: {tender_id}\n\n" + separator.join(sections)

# ============================================================

# HEALTH CHECK

# ============================================================



@app.get("/api/health")

def health():

    logger.debug("Health check requested")

    return {

        "ok": True,

        "service": "TenderIQ API",

    }





# ============================================================

# SIGNUP

# ============================================================



@app.post("/api/auth/signup")

def signup(body: SignupBody):

    logger.info("Signup request received")

    ok, message = core.create_user(

        body.name,

        body.email,

        body.password,

    )



    if not ok:

        logger.warning("Signup rejected by user-creation service")

        raise HTTPException(

            status_code=409,

            detail=message,

        )



    logger.info("User signup completed successfully")

    return {

        "message": message,

    }





# ============================================================

# LOGIN

# ============================================================



@app.post("/api/auth/login")

def login(body: LoginBody):

    logger.info("Login attempt received")

    user = core.authenticate_user(

        body.email,

        body.password,

    )



    if not user:

        raise HTTPException(

            status_code=401,

            detail="Invalid email or password.",

        )



    token = secrets.token_urlsafe(32)

    SESSIONS[token] = user

    logger.info("Login successful; session created")



    return {

        "token": token,

        "user": public_user(user),

    }





# ============================================================

# LOGOUT

# ============================================================



@app.post("/api/auth/logout")

def logout(

    user=Depends(current_user),

    authorization: Optional[str] = Header(default=None),

):

    token = authorization.removeprefix("Bearer ").strip()



    SESSIONS.pop(token, None)

    logger.info("User logged out; session invalidated")



    return {

        "message": "Logged out.",

    }





# ============================================================

# CURRENT USER

# ============================================================



@app.get("/api/me")

def me(user=Depends(current_user)):

    return {

        "user": public_user(user),

    }





# ============================================================

# LIST TENDERS

# ============================================================



# ============================================================
# AUTOMATIC TENDER SUMMARY
# ============================================================

# The summary is built from the same RAG pipeline that answers the quick
# questions, so the answers match exactly what the user would get by clicking
# them. Results are cached per tender so the pipeline runs only once.
TENDER_SUMMARY_CACHE: dict = {}

TENDER_SUMMARY_FIELDS = [
    ("start_date", "Start date", "What is the start date of this tender?"),
    ("end_date", "End date", "What is the bid closing date?"),
    ("opening_date", "Opening date", "What is the bid opening date?"),
    ("bid_to_ra", "Bid to RA enabled", "Is bid to RA enabled for this tender?"),
    ("emd_exemption", "EMD exemption", "Is EMD exemption applicable to this tender?"),
    ("payment_terms", "Payment terms", "What are the payment terms of this tender?"),
    ("pre_bid", "Pre-bid meeting", "What is the pre-bid meeting for this tender?"),
]

SUMMARY_FALLBACK = "The information is not available in the retrieved tender documents."


# The RAG pipeline (embedding model, vector DB, Gemini) is heavy, so summary
# questions run one at a time. Running them in parallel can overload it or hit
# LLM rate limits, which made the whole summary hang.
TENDER_SUMMARY_LOCK = asyncio.Lock()
TENDER_SUMMARY_TIMEOUT_SECONDS = 120


async def _summary_answer(question: str, tender_id: str) -> str:
    """Ask one summary question; never raise, return '' when unavailable."""
    try:
        result = await asyncio.wait_for(
            run_in_threadpool(
                core.answer_question,
                question,
                selected_bid_number=tender_id,
                conversation_history=[],
            ),
            timeout=TENDER_SUMMARY_TIMEOUT_SECONDS,
        )
        candidate = result.get("answer") if isinstance(result, dict) else None
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    except asyncio.TimeoutError:
        logger.error("Tender summary question timed out: tender_id=%s, question=%s", tender_id, question)
    except Exception:
        logger.exception("Tender summary question failed: tender_id=%s", tender_id)
    return ""


@app.get("/api/tender-summary")
async def tender_summary(tender_id: str, field: str, user=Depends(current_user)):
    """Return ONE summary field (e.g. field=start_date) for the selected tender.

    The frontend requests the fields one by one so each line appears as soon as
    its answer is ready. tender_id is a query parameter because GeM bid numbers
    contain slashes, e.g. GEM/2026/B/7442665.
    """
    tenders = refresh_tenders()
    tender_id = (tender_id or "").strip()
    if tender_id not in tenders:
        raise HTTPException(status_code=404, detail="Selected tender was not found.")

    definition = next((f for f in TENDER_SUMMARY_FIELDS if f[0] == field), None)
    if definition is None:
        raise HTTPException(status_code=400, detail="Unknown summary field.")
    key, label, question = definition

    cache_key = (tender_id, key)
    cached = TENDER_SUMMARY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    async with TENDER_SUMMARY_LOCK:
        cached = TENDER_SUMMARY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        answer = await _summary_answer(question, tender_id)

        # Include the EMD amount in the existing EMD exemption summary.
        # Use the same question as the chat quick-question card so the
        # amount is retrieved through the same RAG pipeline.
        if key == "emd_exemption":
            emd_amount_answer = await _summary_answer(
                "What is the EMD amount?",
                tender_id,
            )

            amount_is_available = (
                bool(emd_amount_answer)
                and emd_amount_answer != SUMMARY_FALLBACK
                and not re.search(
                    r"\b(?:not available|not mentioned|not specified|not found|"
                    r"cannot find|could not find|no emd amount)\b",
                    emd_amount_answer,
                    re.IGNORECASE,
                )
            )

            if amount_is_available:
                if answer and answer != SUMMARY_FALLBACK:
                    answer = f"{answer}\n\nEMD amount: {emd_amount_answer}"
                else:
                    answer = (
                        f"EMD exemption information is not available in the "
                        f"retrieved tender documents.\n\n"
                        f"EMD amount: {emd_amount_answer}"
                    )

    payload = {
        "key": key,
        "label": label,
        "answer": answer or SUMMARY_FALLBACK,
        "available": bool(answer) and answer != SUMMARY_FALLBACK,
    }
    # Cache only real answers so a temporary failure is retried next time.
    if payload["available"]:
        TENDER_SUMMARY_CACHE[cache_key] = payload
    return payload


@app.get("/api/tenders")

def get_tenders(user=Depends(current_user)):

    tenders = refresh_tenders()

    logger.info("Tender list requested; tender_count=%d", len(tenders))



    return {

        "tenders": [

            {

                "tender_id": tender_id,

                **item,

            }

            for tender_id, item in tenders.items()

        ]

    }





# ============================================================

# PERMANENT CHAT HISTORY

# ============================================================



def _chat_db_path():

    if core is None:

        raise RuntimeError("TenderIQ core module has not been initialized.")

    return core.AUTH_DB





def init_chat_history_db():

    """Create chat-history tables in the existing authentication database."""

    conn = sqlite3.connect(_chat_db_path())

    try:

        conn.execute("""

            CREATE TABLE IF NOT EXISTS chat_sessions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                title TEXT NOT NULL DEFAULT 'New Chat',

                tender_id TEXT,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL

            )

        """)

        conn.execute("""

            CREATE TABLE IF NOT EXISTS chat_messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                chat_id INTEGER NOT NULL,

                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),

                content TEXT NOT NULL,

                created_at TEXT NOT NULL,

                FOREIGN KEY(chat_id) REFERENCES chat_sessions(id) ON DELETE CASCADE

            )

        """)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_updated ON chat_sessions(user_id, updated_at)")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_messages_chat_id ON chat_messages(chat_id, id)")

        conn.commit()

    finally:

        conn.close()





def _owned_chat(conn, chat_id, user_id):

    row = conn.execute(

        "SELECT id, user_id, title, tender_id, created_at, updated_at FROM chat_sessions WHERE id = ? AND user_id = ?",

        (chat_id, user_id),

    ).fetchone()

    return row





@app.get("/api/chat-history")

def list_chat_history(user=Depends(current_user)):

    conn = sqlite3.connect(_chat_db_path())

    conn.row_factory = sqlite3.Row

    try:

        rows = conn.execute(

            "SELECT id, title, tender_id, created_at, updated_at FROM chat_sessions WHERE user_id = ? ORDER BY updated_at DESC, id DESC",

            (user["id"],),

        ).fetchall()

        return {"chats": [dict(row) for row in rows]}

    finally:

        conn.close()





@app.get("/api/chat-history/{chat_id}")

def get_chat_history(chat_id: int, user=Depends(current_user)):

    conn = sqlite3.connect(_chat_db_path())

    conn.row_factory = sqlite3.Row

    try:

        chat_row = conn.execute(

            "SELECT id, title, tender_id, created_at, updated_at FROM chat_sessions WHERE id = ? AND user_id = ?",

            (chat_id, user["id"]),

        ).fetchone()

        if chat_row is None:

            raise HTTPException(status_code=404, detail="Chat not found.")

        messages = conn.execute(

            "SELECT id, role, content, created_at FROM chat_messages WHERE chat_id = ? ORDER BY id ASC",

            (chat_id,),

        ).fetchall()

        return {"chat": dict(chat_row), "messages": [dict(row) for row in messages]}

    finally:

        conn.close()





@app.delete("/api/chat-history/{chat_id}")

def delete_chat_history(chat_id: int, user=Depends(current_user)):

    conn = sqlite3.connect(_chat_db_path())

    try:

        conn.execute("PRAGMA foreign_keys = ON")

        row = _owned_chat(conn, chat_id, user["id"])

        if row is None:

            raise HTTPException(status_code=404, detail="Chat not found.")

        conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))

        conn.execute("DELETE FROM chat_sessions WHERE id = ? AND user_id = ?", (chat_id, user["id"]))

        conn.commit()

        return {"message": "Chat deleted."}

    finally:

        conn.close()





# ============================================================

# ASK A QUESTION ABOUT A TENDER (AND SAVE THE EXCHANGE)

# ============================================================



@app.post("/api/chat")
async def chat(body: ChatBody, user=Depends(current_user)):
    """Answer a tender question and persist both sides of the exchange."""
    logger.info("Chat request received: user_id=%s", user["id"])

    tenders = refresh_tenders()
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    tender_id = body.tender_id.strip() if body.tender_id else None
    if tender_id and tender_id not in tenders:
        raise HTTPException(status_code=404, detail="Selected tender was not found.")

    conn = sqlite3.connect(_chat_db_path())
    conn.row_factory = sqlite3.Row
    now = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    try:
        if body.chat_id is not None:
            existing = conn.execute(
                "SELECT id FROM chat_sessions WHERE id = ? AND user_id = ?",
                (body.chat_id, user["id"]),
            ).fetchone()
            if existing is None:
                raise HTTPException(status_code=404, detail="Chat not found.")
            chat_id = existing["id"]
        else:
            cursor = conn.execute(
                "INSERT INTO chat_sessions(user_id, title, tender_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user["id"], question[:80], tender_id, now, now),
            )
            chat_id = cursor.lastrowid

        conn.execute(
            "INSERT INTO chat_messages(chat_id, role, content, created_at) "
            "VALUES (?, 'user', ?, ?)",
            (chat_id, question, now),
        )
        conn.execute(
            "UPDATE chat_sessions SET updated_at = ?, "
            "tender_id = COALESCE(?, tender_id) WHERE id = ? AND user_id = ?",
            (now, tender_id, chat_id, user["id"]),
        )
        conn.commit()
    except HTTPException:
        conn.rollback()
        raise
    except Exception:
        conn.rollback()
        logger.exception("Failed to save user message: user_id=%s", user["id"])
        raise HTTPException(status_code=500, detail="Unable to save your message.")
    finally:
        conn.close()

    history = [
        {"role": item.role, "content": item.content.strip()[:5000]}
        for item in body.conversation_history[-50:]
        if item.content.strip()
    ]

    fallback = (
        "The information is not available in the retrieved tender documents."
    )
    answer = fallback

    try:
        logger.info(
            "Tender question processing started: chat_id=%s",
            chat_id,
        )

        # Specification requests use direct text reading.
        # They do not invoke the existing RAG pipeline.
        if _is_specification_request(question):

            if not tender_id:
                answer = (
                    "Please select a tender first so I can retrieve "
                    "its specification document."
                )
            else:
                answer = await run_in_threadpool(
                    _read_specification_text,
                    tender_id,
                )

            logger.info(
                "Direct specification response generated: "
                "chat_id=%s, tender_id=%s",
                chat_id,
                tender_id,
            )

        else:
            # All other questions continue using the existing pipeline.
            result = await run_in_threadpool(
                core.answer_question,
                question,
                selected_bid_number=tender_id,
                conversation_history=history,
            )

            candidate = (
                result.get("answer")
                if isinstance(result, dict)
                else None
            )

            if isinstance(candidate, str) and candidate.strip():
                answer = candidate.strip()
            else:
                logger.warning(
                    "Empty or invalid answer returned: chat_id=%s",
                    chat_id,
                )

        logger.info(
            "Tender question processing completed: chat_id=%s",
            chat_id,
        )

    except Exception:
        logger.exception(
            "Chat answer processing failed: chat_id=%s, user_id=%s",
            chat_id,
            user["id"],
        )
        answer = (
            "I couldn't read the specification information right now. "
            "Please check the backend logs."
            if _is_specification_request(question)
            else fallback
        )

    conn = sqlite3.connect(_chat_db_path())
    try:
        now = __import__("datetime").datetime.now().isoformat(timespec="seconds")
        conn.execute(
            "INSERT INTO chat_messages(chat_id, role, content, created_at) "
            "VALUES (?, 'assistant', ?, ?)",
            (chat_id, answer, now),
        )
        conn.execute(
            "UPDATE chat_sessions SET updated_at = ? WHERE id = ? AND user_id = ?",
            (now, chat_id, user["id"]),
        )
        conn.commit()
        logger.info("Assistant response saved: chat_id=%s", chat_id)
    except Exception:
        conn.rollback()
        logger.exception("Failed to save assistant response: chat_id=%s", chat_id)
        raise HTTPException(
            status_code=500,
            detail="Answer generated but chat history could not be saved.",
        )
    finally:
        conn.close()

    return {"answer": answer, "chat_id": chat_id}


# ============================================================
# NOTIFICATION RECIPIENTS (EXTRA E-MAIL ADDRESSES)
# ============================================================

@app.get("/api/recipients")
def list_recipients(user=Depends(current_user)):
    return {
        "recipients": core.list_notification_recipients(user["id"]),
    }


@app.post("/api/recipients")
def add_recipient(body: RecipientBody, user=Depends(current_user)):
    ok, message, recipient = core.add_notification_recipient(
        user["id"],
        body.name,
        body.email,
    )

    if not ok:
        raise HTTPException(status_code=409, detail=message)

    return {
        "message": message,
        "recipient": recipient,
    }


@app.delete("/api/recipients/{recipient_id}")
def delete_recipient(recipient_id: int, user=Depends(current_user)):
    if not core.delete_notification_recipient(user["id"], recipient_id):
        raise HTTPException(status_code=404, detail="Recipient not found.")

    return {"message": "Recipient removed."}


# ============================================================

# GET NOTIFICATIONS

# ============================================================



@app.get("/api/notifications")

def notifications(user=Depends(current_user)):

    logger.info("Notification list requested")

    rows = core.check_and_create_notifications(

        user["id"]

    )

    logger.info("Notifications prepared; count=%d", len(rows))



    return {

        "notifications": [

            {

                "id": row[0],

                "tender_id": row[1],

                "type": row[2],

                "message": row[3],

                "created_at": row[4],

                "is_read": bool(row[5]),

            }

            for row in rows

        ]

    }





# ============================================================

# MARK ALL NOTIFICATIONS AS READ

# ============================================================



@app.post("/api/notifications/read-all")

def read_all_notifications(

    user=Depends(current_user),

):

    core.mark_all_notifications_read(user["id"])

    logger.info("User notifications marked as read")



    return {

        "message": "Notifications marked as read.",

    }





# ============================================================

# UPLOAD AND PROCESS A NEW TENDER PDF

# ============================================================



def _download_specification_documents(pdf_path: Path, bid_number: str) -> dict:
    """
    Find GeM specification hyperlinks and save PDFs to:
        data/specifications/<sanitized_bid>/specification_1.pdf

    Detection uses BOTH URL patterns and the visible link context in the PDF.
    This matters because GeM often labels the annotation "View File", while
    the URL itself contains only an uploaded-document path.
    """
    result = {
        "status": "no_links_found",
        "downloaded": [],
        "failed": [],
        "links_found": [],
    }
    specification_urls = []

    try:
        import fitz

        with fitz.open(pdf_path) as document:
            seen = set()
            for page_number, page in enumerate(document, start=1):
                words = page.get_text("words")
                for link in page.get_links():
                    url = (link.get("uri") or "").strip()
                    if not url:
                        continue

                    parsed = urlparse(url)
                    host = (parsed.hostname or "").lower().rstrip(".")
                    path_lower = (parsed.path or "").lower()
                    filename_lower = Path(parsed.path or "").name.lower()
                    is_gem_host = host == "gem.gov.in" or host.endswith(".gem.gov.in")
                    is_https_pdf = (
                        parsed.scheme.lower() == "https"
                        and is_gem_host
                        and (
                            path_lower.endswith(".pdf")
                            or filename_lower.endswith(".pdf")
                        )
                    )

                    # GeM tender tables often place "Specification Document" in
                    # the left cell and the clickable "View File" annotation far
                    # to the right. Do NOT restrict words by horizontal distance:
                    # that was excluding the label and causing specification_candidates=0.
                    rect = link.get("from")
                    nearby_line = ""
                    if rect is not None:
                        try:
                            rect = fitz.Rect(rect)
                            link_mid_y = (rect.y0 + rect.y1) / 2
                            row_words = []
                            for word in words:
                                x0, y0, x1, y1, word_text = word[:5]
                                word_mid_y = (y0 + y1) / 2
                                # Allow for PDF text baselines / table cell alignment.
                                same_row = abs(word_mid_y - link_mid_y) <= 18
                                if same_row:
                                    row_words.append((x0, str(word_text)))
                            nearby_line = " ".join(
                                item[1] for item in sorted(row_words, key=lambda item: item[0])
                            ).lower()
                            nearby_line = re.sub(r"\s+", " ", nearby_line).strip()
                        except Exception:
                            nearby_line = ""

                    url_looks_like_spec = (
                        "specificationdocument" in path_lower
                        or "specification_document" in path_lower
                        or "specificationdocument" in (parsed.query or "").lower()
                        or (
                            "/orderitem/boqdocument/" in path_lower
                            and filename_lower.startswith("spec")
                        )
                        or filename_lower.startswith("specification")
                        or re.search(r"(^|[/_-])spec([0-9_-]|$)", filename_lower) is not None
                    )
                    normalized_nearby = re.sub(r"[^a-z0-9]+", " ", nearby_line).strip()
                    nearby_text_looks_like_spec = (
                        "specification document" in normalized_nearby
                        or "technical specification" in normalized_nearby
                        or "product specification" in normalized_nearby
                        or "item specification" in normalized_nearby
                        or re.search(r"\bspecifications?\b", normalized_nearby) is not None
                    )

                    # A URL can be identified by its URL naming OR by the
                    # visible "Specification Document | View File" row.
                    is_candidate = is_https_pdf and (
                        url_looks_like_spec or nearby_text_looks_like_spec
                    )

                    if is_gem_host and (
                        path_lower.endswith(".pdf") or filename_lower.endswith(".pdf")
                    ):
                        result["links_found"].append({
                            "page": page_number,
                            "url": url[:500],
                            "candidate": bool(is_candidate),
                            "nearby_text": nearby_line[:180],
                        })

                    if is_candidate and url not in seen:
                        seen.add(url)
                        specification_urls.append(url)

        logger.info(
            "Specification hyperlink scan: bid=%s source=%s official_pdf_links=%d "
            "specification_candidates=%d details=%s",
            bid_number,
            pdf_path,
            len(result["links_found"]),
            len(specification_urls),
            result["links_found"][:15],
        )
    except Exception as exc:
        logger.exception(
            "Could not inspect tender PDF hyperlinks for bid=%s source=%s",
            bid_number, pdf_path,
        )
        result["status"] = "link_extraction_failed"
        result["failed"].append({"reason": str(exc)[:500]})
        return result

    if not specification_urls:
        logger.warning(
            "No specification hyperlinks found: bid=%s source=%s official_pdf_links=%d",
            bid_number, pdf_path, len(result["links_found"]),
        )
        return result

    safe_bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(bid_number)).strip("._")
    if not safe_bid:
        result["status"] = "invalid_bid_number"
        return result

    spec_dir = PROJECT_ROOT / "data" / "specifications" / safe_bid
    spec_dir.mkdir(parents=True, exist_ok=True)
    result["status"] = "completed"

    for index, url in enumerate(specification_urls, start=1):
        target = spec_dir / f"specification_{index}.pdf"

        # Keep only an existing file with a real PDF signature.
        if target.is_file() and target.stat().st_size > 4:
            try:
                with target.open("rb") as existing:
                    if existing.read(4) == b"%PDF":
                        result["downloaded"].append({
                            "filename": target.name,
                            "status": "already_exists",
                            "path": str(target),
                        })
                        continue
            except OSError:
                pass

        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 Chrome/126 Safari/537.36"
                    ),
                    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
                    "Referer": "https://bidplus.gem.gov.in/",
                },
            )

            import ssl
            payload = None
            first_error = None
            try:
                with urllib.request.urlopen(
                    request, timeout=40, context=ssl.create_default_context()
                ) as response:
                    final_url = urlparse(response.geturl())
                    final_host = (final_url.hostname or "").lower().rstrip(".")
                    if final_url.scheme.lower() != "https" or not (
                        final_host == "gem.gov.in" or final_host.endswith(".gem.gov.in")
                    ):
                        raise ValueError(
                            f"Specification URL redirected to an unexpected host: {response.geturl()}"
                        )
                    payload = response.read(25 * 1024 * 1024 + 1)
            except Exception as exc:
                first_error = exc
                try:
                    import truststore
                    retry_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                    with urllib.request.urlopen(
                        request, timeout=40, context=retry_context
                    ) as response:
                        final_url = urlparse(response.geturl())
                        final_host = (final_url.hostname or "").lower().rstrip(".")
                        if final_url.scheme.lower() != "https" or not (
                            final_host == "gem.gov.in" or final_host.endswith(".gem.gov.in")
                        ):
                            raise ValueError(
                                f"Specification URL redirected to an unexpected host: {response.geturl()}"
                            )
                        payload = response.read(25 * 1024 * 1024 + 1)
                except Exception as retry_exc:
                    raise RuntimeError(
                        f"default HTTPS attempt failed: {first_error}; "
                        f"truststore retry failed: {retry_exc}"
                    ) from retry_exc

            if len(payload) > 25 * 1024 * 1024:
                raise ValueError("Specification PDF exceeds the 25 MB download limit")
            if not payload or not payload.startswith(b"%PDF"):
                preview = (payload or b"")[:160].decode(
                    "utf-8", errors="replace"
                ).replace("\n", " ")
                raise ValueError(
                    f"GeM link did not return PDF bytes (response starts: {preview!r})"
                )

            temp_target = target.with_suffix(target.suffix + ".part")
            temp_target.write_bytes(payload)
            temp_target.replace(target)

            result["downloaded"].append({
                "filename": target.name,
                "status": "downloaded",
                "bytes": len(payload),
                "path": str(target),
            })
            logger.info(
                "Specification document downloaded: bid=%s url=%s path=%s bytes=%d",
                bid_number, url, target, len(payload),
            )
        except Exception as exc:
            failure = {
                "filename": target.name,
                "url": url[:500],
                "reason": str(exc)[:700],
            }
            result["failed"].append(failure)
            logger.warning(
                "Specification download failed: bid=%s index=%d url=%s reason=%s",
                bid_number, index, url[:300], str(exc)[:700],
            )

    if result["failed"]:
        result["status"] = "partial_failure" if result["downloaded"] else "failed"
    elif result["downloaded"]:
        result["status"] = "completed"
    return result


def _extract_downloaded_specification_text(bid_number: str) -> dict:
    """Run the existing specification extractor after linked PDFs are saved."""
    script = (
        core.PROJECT_ROOT
        / "src"
        / "document_specification_pipeline"
        / "extract_specification_text.py"
    )
    if not script.is_file():
        return {"status": "extractor_not_found", "reason": str(script)}

    try:
        completed = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(core.PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if completed.returncode != 0:
            logger.warning(
                "Specification extraction failed for bid=%s, returncode=%s, stderr=%s",
                bid_number, completed.returncode, (completed.stderr or "")[-1500:],
            )
            return {
                "status": "failed",
                "returncode": completed.returncode,
                "reason": (completed.stderr or completed.stdout or "Extractor returned a non-zero exit code")[-1500:],
            }
        logger.info(
            "Specification extraction completed for bid=%s: %s",
            bid_number, (completed.stdout or "")[-1200:],
        )
        return {"status": "completed", "output": (completed.stdout or "")[-1200:]}
    except Exception as exc:
        logger.exception("Could not run specification extractor for bid=%s", bid_number)
        return {"status": "failed", "reason": str(exc)[:500]}


def _extract_bid_numbers_from_pdf_bytes(content: bytes) -> set[str]:

    """Extract GeM bid numbers from an uploaded PDF without relying on its filename."""

    text_parts = []

    try:

        import fitz  # PyMuPDF, already used by the document pipeline

        with fitz.open(stream=content, filetype="pdf") as document:

            for page in document:

                text_parts.append(page.get_text())

    except Exception:

        # Fallback can still find IDs in PDFs whose text is stored plainly.

        text_parts.append(content.decode("latin-1", errors="ignore"))



    searchable_text = "\\\n".join(text_parts)

    return {

        match.group(0).upper()

        for match in re.finditer(

                r"\bGEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+\b",

            searchable_text,

            re.IGNORECASE,

        )

    }





def _existing_bid_numbers_from_chunks(chunks_path: Path) -> set[str]:

    """Read existing tender IDs from the canonical production chunks.json."""

    if not chunks_path.is_file():

        return set()



    try:

        with chunks_path.open("r", encoding="utf-8") as handle:

            payload = json.load(handle)

    except (OSError, json.JSONDecodeError):

        # Do not incorrectly label a tender as a duplicate if the file

        # cannot be read; the indexing pipeline will report data problems.

        return set()



    chunks = payload.get("chunks", []) if isinstance(payload, dict) else payload

    if not isinstance(chunks, list):

        return set()



    existing = set()

    for chunk in chunks:

        if not isinstance(chunk, dict):

            continue



        for key in ("bid_number", "tender_id"):

            value = str(chunk.get(key) or "").strip().upper()

            match = re.search(

                r"\bGEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+\b",

                value,

                re.IGNORECASE,

            )

            if match:

                existing.add(_canonical_bid_number(match.group(0)))



        # Some chunk formats keep the bid number only in serialized metadata.

        serialized = json.dumps(chunk, ensure_ascii=False)

        for match in re.finditer(

                r"\bGEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+\b",

            serialized,

            re.IGNORECASE,

        ):

                existing.add(_canonical_bid_number(match.group(0)))



    return existing





def _canonical_bid_number(value: str) -> str:

    return re.sub(r"\s+", "", value).upper()





@app.post("/api/tenders/upload")

async def upload_tender(

    file: UploadFile = File(...),

    user=Depends(current_user),

):

    # Prevent directory paths from being supplied in filenames.

    filename = Path(file.filename or "").name

    print("UPLOAD TRACE 1: Endpoint entered", flush=True)
    logger.info("Tender PDF upload request received")



    if (

        not filename

        or not filename.lower().endswith(".pdf")

    ):

        raise HTTPException(

            status_code=400,

            detail="Please upload a PDF file.",

        )



    upload_dir = core.PROJECT_ROOT / "data" / "raw"



    upload_dir.mkdir(

        parents=True,

        exist_ok=True,

    )



    print("UPLOAD TRACE 2: Reading PDF", flush=True)
    content = await file.read()
    print(f"UPLOAD TRACE 3: PDF read complete, size={len(content)}", flush=True)



    if not content.startswith(b"%PDF"):

        logger.warning("Tender upload rejected: file does not have a PDF signature")

        raise HTTPException(

            status_code=400,

            detail=(

                "The uploaded file does not appear to be "

                "a valid PDF."

            ),

        )



    # Duplicate detection is based on the actual GeM bid number in

    # production chunks.json, not on whether a filename exists in data/raw.

    #TEMPORARY REPLACE THIS FOLLOWING THREE LINES
    #uploaded_bids = _extract_bid_numbers_from_pdf_bytes(content)

    #existing_bids = _existing_bid_numbers_from_chunks(core.PRODUCTION_CHUNKS)

    #duplicates = uploaded_bids & existing_bids

    print("UPLOAD TRACE 4: Starting bid extraction", flush=True)
    logger.info("UPLOAD DEBUG: Starting PDF bid-number extraction")

    uploaded_bids = _extract_bid_numbers_from_pdf_bytes(content)

    print(f"UPLOAD TRACE 5: Bid extraction complete: {uploaded_bids}", flush=True)
    logger.info(
        "UPLOAD DEBUG: PDF extraction completed. Found %s bid numbers",
        len(uploaded_bids)
    )

    logger.info("UPLOAD DEBUG: Starting existing chunks scan")

    existing_bids = _existing_bid_numbers_from_chunks(core.PRODUCTION_CHUNKS)

    logger.info(
        "UPLOAD DEBUG: Existing chunks scan completed. Found %s bid numbers",
        len(existing_bids)
    )

    print("UPLOAD TRACE 6: Starting duplicate check", flush=True)
    duplicates = uploaded_bids & existing_bids

    logger.info(
        "UPLOAD DEBUG: Duplicate check completed. Found %s duplicates",
        len(duplicates)
    )



    if duplicates:

        duplicate_key = sorted(duplicates)[0]
        duplicate_match = re.fullmatch(r"GEM(\d{4})B(\d+)", duplicate_key, re.IGNORECASE)
        duplicate_bid = (
            f"GEM/{duplicate_match.group(1)}/B/{duplicate_match.group(2)}"
            if duplicate_match else duplicate_key
        )
        logger.warning("Duplicate tender upload detected; refreshing specification only: bid_number=%s", duplicate_bid)

        # A tender may already be indexed while its specification download was
        # missed by an earlier version. Use the newly uploaded PDF only to
        # repair the specification sidecar; do not re-index duplicate chunks.
        repair_dir = core.PROJECT_ROOT / "data" / "raw"
        repair_dir.mkdir(parents=True, exist_ok=True)
        safe_duplicate_bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", duplicate_bid).strip("._")
        repair_pdf = repair_dir / f"__specification_repair_{safe_duplicate_bid}.pdf"
        try:
            repair_pdf.write_bytes(content)
            repair_result = await run_in_threadpool(
                _download_specification_documents, repair_pdf, duplicate_bid
            )
            spec_folder = PROJECT_ROOT / "data" / "specifications" / safe_duplicate_bid
            if spec_folder.is_dir() and any(spec_folder.rglob("*.pdf")):
                extraction_result = await run_in_threadpool(
                    _extract_downloaded_specification_text, duplicate_bid
                )
                logger.info(
                    "Duplicate tender specification repair: bid=%s download=%s extraction=%s",
                    duplicate_bid, repair_result.get("status"), extraction_result.get("status"),
                )
            else:
                logger.warning(
                    "Duplicate tender specification repair found no downloaded PDF: bid=%s result=%s",
                    duplicate_bid, repair_result,
                )
        except Exception:
            logger.exception("Specification repair failed for already-indexed bid=%s", duplicate_bid)
        finally:
            try:
                repair_pdf.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary specification-repair PDF: %s", repair_pdf)

        raise HTTPException(
            status_code=409,
            detail=(
                f"Tender {duplicate_bid} is already indexed and was not indexed again. "
                "TenderIQ attempted to refresh its linked specification document; "
                "check backend logs for the specification download/extraction result."
            ),
        )



    # A stale raw PDF (for example, left behind after a failed run) must

    # not block a new upload. Keep both files by selecting a unique filename.

    destination = upload_dir / filename

    if destination.exists():

        stem = Path(filename).stem

        suffix = Path(filename).suffix

        counter = 1

        while destination.exists():

            destination = upload_dir / f"{stem}_upload_{counter}{suffix}"

            counter += 1



    destination.write_bytes(content)
    logger.info("Tender PDF saved for processing: filename=%s, size_bytes=%d", destination.name, len(content))

    try:

        print("UPLOAD TRACE 7: Starting core processing", flush=True)
        logger.info("Tender processing started")

        result = await run_in_threadpool(

            core.process_uploaded_tender,

            destination,

        )

        print("UPLOAD TRACE 8: Core processing completed", flush=True)

        # The upload-time PDF text scan may miss a bid number that the main
        # tender pipeline successfully extracts. Prefer the processed records
        # and fall back to the upload-time scan if needed.
        specification_result = {"status": "skipped_no_bid_number", "downloaded": [], "failed": []}
        bid_for_specs = None
        for record in result.get("records", []):
            candidate = record.get("tender_id") or record.get("bid_number")
            if candidate and re.search(r"GEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+", str(candidate), re.IGNORECASE):
                bid_for_specs = str(candidate)
                break
        if not bid_for_specs and uploaded_bids:
            uploaded_key = sorted(uploaded_bids)[0]
            uploaded_match = re.fullmatch(r"GEM(\d{4})B(\d+)", uploaded_key, re.IGNORECASE)
            bid_for_specs = (
                f"GEM/{uploaded_match.group(1)}/B/{uploaded_match.group(2)}"
                if uploaded_match else uploaded_key
            )

        if bid_for_specs:
            try:
                specification_result = await run_in_threadpool(
                    _download_specification_documents,
                    destination,
                    bid_for_specs,
                )
            except Exception as spec_exc:
                # Specification downloads are best-effort and must not undo
                # successful tender indexing.
                logger.exception("Specification download step failed for bid=%s", bid_for_specs)
                specification_result = {
                    "status": "failed",
                    "downloaded": [],
                    "failed": [{"reason": str(spec_exc)[:300]}],
                }

        logger.info(
            "Specification download summary: status=%s, downloaded=%d, failed=%d",
            specification_result.get("status"),
            len(specification_result.get("downloaded", [])),
            len(specification_result.get("failed", [])),
        )
        logger.info("Specification download details for bid=%s: %s", bid_for_specs, specification_result)

        # Extract text immediately after download so the direct specification
        # answer handler can read data/processed/specifications/<BID>/*.txt.
        if bid_for_specs:
            safe_spec_bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", bid_for_specs).strip("._")
            spec_folder = PROJECT_ROOT / "data" / "specifications" / safe_spec_bid
            has_spec_pdf = spec_folder.is_dir() and any(spec_folder.rglob("*.pdf"))
            if has_spec_pdf:
                extraction_result = await run_in_threadpool(
                    _extract_downloaded_specification_text,
                    bid_for_specs,
                )
                specification_result["extraction"] = extraction_result
                logger.info(
                    "Specification extraction summary: bid=%s status=%s",
                    bid_for_specs,
                    extraction_result.get("status"),
                )

        # Refresh the tender list so the newly processed

        # tender can appear in the Select Tender dropdown.

        refresh_tenders()
        TENDER_SUMMARY_CACHE.clear()

        logger.info(

            "Tender processing completed: new_chunks=%s, final_vectors=%s",

            result.get("new_chunks"),

            result.get("final_vectors"),

        )



        return {

            "message": (

                f"Tender added successfully: "

                f"{result['new_chunks']} new chunks indexed. "

                f"ChromaDB now contains "

                f"{result['final_vectors']} vectors."

            ),

            "records": result["records"],

            "new_chunks": result["new_chunks"],

            "final_vectors": result["final_vectors"],

            "specification_documents": specification_result,

            "tenders": [

                {

                    "tender_id": tender_id,

                    **item,

                }

                for tender_id, item in core.TENDERS.items()

            ],

        }



    except Exception as exc:

        logger.exception("Tender PDF processing failed")

        raise HTTPException(

            status_code=500,

            detail=(

                "Tender processing failed. "

                "Check backend logs. "

                f"{str(exc)[-1500:]}"

            ),

        ) from exc
