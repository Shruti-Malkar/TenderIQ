from __future__ import annotations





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
    """Return all specification text for the selected tender without using RAG."""

    safe_bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", tender_id).strip("._")
    if not safe_bid:
        return "The selected tender number is invalid."

    # Download helper stores PDFs beside the processed tender data.
    raw_dir = core.PROJECT_ROOT / "data" / "processed" / "specifications" / safe_bid
    # Extractor output is stored here.
    extracted_dir = core.PROJECT_ROOT / "data" / "processed" / "specifications" / safe_bid

    text_files = sorted(
        path for path in extracted_dir.rglob("*.txt")
        if path.is_file()
    ) if extracted_dir.is_dir() else []

    sections = []
    for text_file in text_files:
        try:
            document_text = text_file.read_text(encoding="utf-8").strip()
        except OSError:
            logger.exception("Could not read specification text: %s", text_file)
            continue
        if document_text:
            sections.append(f"Specification Document: {text_file.name}\n\n{document_text}")

    # If the extraction script has not been run yet, read the downloaded PDFs
    # directly as a safe fallback. This still bypasses LLM/RAG/embeddings.
    if not sections and raw_dir.is_dir():
        pdf_files = sorted(
            path for path in raw_dir.rglob("*.pdf")
            if path.is_file()
        )
        for pdf_file in pdf_files:
            try:
                import fitz
                with fitz.open(pdf_file) as document:
                    page_texts = [
                        f"--- Page {index} ---\n{page.get_text('text').strip()}"
                        for index, page in enumerate(document, start=1)
                        if page.get_text("text").strip()
                    ]
                document_text = "\n\n".join(page_texts).strip()
            except Exception:
                logger.exception("Could not extract text from specification PDF: %s", pdf_file)
                continue
            if document_text:
                sections.append(
                    f"Specification Document: {pdf_file.name}\n\n{document_text}"
                )

    if not sections:
        return (
            "No specification text was found for this tender. Please confirm "
            "that the specification PDF was downloaded and run "
            "src/document_specification_pipeline/extract_specification_text.py. "
            "Scanned PDFs may require OCR."
        )

    separator = "\n\n" + ("=" * 60) + "\n\n"
    return (
        f"Specification Information\nTender Number: {tender_id}\n\n"
        + separator.join(sections)
    )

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
    """Download linked GeM buyer specification PDFs into a bid-specific folder.

    Only HTTPS links hosted by mkp.gem.gov.in whose path identifies a
    SpecificationDocument are accepted. Download failures are returned as
    status details and must not prevent the tender's normal processing.
    """
    result = {"status": "no_links_found", "downloaded": [], "failed": []}
    try:
        import fitz  # PyMuPDF is already used by the document pipeline

        with fitz.open(pdf_path) as document:
            specification_urls = []
            for page in document:
                for link in page.get_links():
                    url = link.get("uri")
                    if not url:
                        continue
                    parsed = urlparse(url)
                    if (
                        parsed.scheme == "https"
                        and parsed.hostname == "mkp.gem.gov.in"
                        and "SpecificationDocument" in parsed.path
                        and url not in specification_urls
                    ):
                        specification_urls.append(url)
    except Exception as exc:
        logger.exception("Could not inspect tender PDF hyperlinks for bid=%s", bid_number)
        result["status"] = "link_extraction_failed"
        result["failed"].append({"reason": str(exc)})
        return result

    if not specification_urls:
        return result

    safe_bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", bid_number).strip("._")
    if not safe_bid:
        result["status"] = "invalid_bid_number"
        return result

    spec_dir = pdf_path.parents[1] / "specifications" / safe_bid
    spec_dir.mkdir(parents=True, exist_ok=True)
    result["status"] = "completed"

    for index, url in enumerate(specification_urls, start=1):
        target = spec_dir / f"specification_{index}.pdf"
        if target.exists() and target.stat().st_size > 0:
            result["downloaded"].append({"filename": target.name, "status": "already_exists"})
            continue
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "TenderIQ/1.0", "Accept": "application/pdf,*/*;q=0.8"},
            )
            # Use the operating system's trusted certificate store (Windows on
            # the current deployment) rather than disabling TLS verification.
            # This can trust enterprise/root certificates installed for the user.
            import ssl
            try:
                import truststore
            except ImportError as exc:
                raise RuntimeError(
                    "TLS certificate verification needs the 'truststore' package. "
                    "Install it in the backend virtual environment with: "
                    "python -m pip install truststore"
                ) from exc
            ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            with urllib.request.urlopen(request, timeout=25, context=ssl_context) as response:
                final_url = urlparse(response.geturl())
                if final_url.scheme != "https" or final_url.hostname != "mkp.gem.gov.in":
                    raise ValueError("Specification URL redirected to an untrusted host")
                content_type = (response.headers.get("Content-Type") or "").lower()
                payload = response.read(25 * 1024 * 1024 + 1)
            if len(payload) > 25 * 1024 * 1024:
                raise ValueError("Specification PDF exceeds the 25 MB download limit")
            if not payload.startswith(b"%PDF"):
                raise ValueError(f"Downloaded content is not a PDF (content-type={content_type or 'unknown'})")
            target.write_bytes(payload)
            result["downloaded"].append({"filename": target.name, "status": "downloaded"})
            logger.info("Specification document downloaded: bid=%s, filename=%s", bid_number, target.name)
        except Exception as exc:
            result["failed"].append({"filename": target.name, "reason": str(exc)[:300]})
            logger.warning(
                "Specification download failed: bid=%s, index=%d, reason=%s",
                bid_number, index, str(exc)[:300],
            )

    if result["failed"]:
        result["status"] = "partial_failure" if result["downloaded"] else "failed"
    return result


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



    content = await file.read()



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

    uploaded_bids = _extract_bid_numbers_from_pdf_bytes(content)

    existing_bids = _existing_bid_numbers_from_chunks(core.PRODUCTION_CHUNKS)

    duplicates = uploaded_bids & existing_bids



    if duplicates:

        duplicate_bid = sorted(duplicates)[0]

        logger.warning("Duplicate tender upload rejected: bid_number=%s", duplicate_bid)

        raise HTTPException(

            status_code=409,

            detail=(

                f"Tender {duplicate_bid} is already indexed in chunks.json. "

                "It has not been uploaded again."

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

        logger.info("Tender processing started")

        result = await run_in_threadpool(

            core.process_uploaded_tender,

            destination,

        )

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
            bid_for_specs = sorted(uploaded_bids)[0]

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

        # Refresh the tender list so the newly processed

        # tender can appear in the Select Tender dropdown.

        refresh_tenders()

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
