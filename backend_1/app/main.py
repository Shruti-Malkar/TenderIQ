from __future__ import annotations

import re
import secrets
import subprocess
import sys

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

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

    print("\n" + "=" * 70)
    print("TENDERIQ STARTUP: EXPIRED-TENDER CLEANUP")
    print("=" * 70)

    # --------------------------------------------------------
    # STEP 1: Verify that the cleanup script exists.
    # --------------------------------------------------------

    if not CLEANUP_SCRIPT.is_file():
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
        r"Total chunks before cleanup\s*:\s*(\d+)",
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

    print("\nCleanup preview summary:")
    print(f"Expired tenders detected: {expired_tenders}")
    print(f"Total chunks before cleanup: {total_chunks}")

    # --------------------------------------------------------
    # STEP 4: Decide whether cleanup is necessary.
    # --------------------------------------------------------

    if expired_tenders == 0:
        print(
            "\nNo expired tenders found. "
            "No cleanup is required."
        )

    elif total_chunks == 0:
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

        print("Startup cleanup completed successfully.")

    # --------------------------------------------------------
    # STEP 6: Import core only after the cleanup decision.
    # This helps avoid loading the old FAISS index or tender
    # data before cleanup has run.
    # --------------------------------------------------------

    print("\nLoading TenderIQ core module...")

    from . import core as core_module

    core = core_module

    print("TenderIQ core module loaded successfully.")

    print("=" * 70)
    print("TENDERIQ BACKEND STARTING")
    print("=" * 70 + "\n")

    # FastAPI starts accepting requests after this point.
    yield

    # --------------------------------------------------------
    # STEP 7: Shutdown.
    # --------------------------------------------------------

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


class ChatBody(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    tender_id: str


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


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "service": "TenderIQ API",
    }


# ============================================================
# SIGNUP
# ============================================================

@app.post("/api/auth/signup")
def signup(body: SignupBody):
    ok, message = core.create_user(
        body.name,
        body.email,
        body.password,
    )

    if not ok:
        raise HTTPException(
            status_code=409,
            detail=message,
        )

    return {
        "message": message,
    }


# ============================================================
# LOGIN
# ============================================================

@app.post("/api/auth/login")
def login(body: LoginBody):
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
# ASK A QUESTION ABOUT A TENDER
# ============================================================

@app.post("/api/chat")
async def chat(
    body: ChatBody,
    user=Depends(current_user),
):
    tenders = refresh_tenders()

    if body.tender_id not in tenders:
        raise HTTPException(
            status_code=404,
            detail="Selected tender was not found.",
        )

    question = body.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question.",
        )

    full_question = f"{question} for {body.tender_id}"

    try:
        result = await run_in_threadpool(
            core.answer_question,
            full_question,
        )

        answer = (
            result.get("answer")
            or (
                "I couldn't find an answer in the selected "
                "tender document."
            )
        )

        return {
            "answer": answer,
        }

    except Exception as exc:
        print(f"Chat processing error: {exc}")

        return {
            "answer": (
                "Sorry, I couldn't process your question "
                "right now. Please try again."
            )
        }


# ============================================================
# GET NOTIFICATIONS
# ============================================================

@app.get("/api/notifications")
def notifications(user=Depends(current_user)):
    rows = core.check_and_create_notifications(
        user["id"]
    )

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

    return {
        "message": "Notifications marked as read.",
    }


# ============================================================
# UPLOAD AND PROCESS A NEW TENDER PDF
# ============================================================

@app.post("/api/tenders/upload")
async def upload_tender(
    file: UploadFile = File(...),
    user=Depends(current_user),
):
    # Prevent directory paths from being supplied in filenames.
    filename = Path(file.filename or "").name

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

    destination = upload_dir / filename

    if destination.exists():
        raise HTTPException(
            status_code=409,
            detail=(
                f"'{filename}' already exists in the upload "
                "folder. Please use a different filename."
            ),
        )

    content = await file.read()

    if not content.startswith(b"%PDF"):
        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded file does not appear to be "
                "a valid PDF."
            ),
        )

    destination.write_bytes(content)

    try:
        result = await run_in_threadpool(
            core.process_uploaded_tender,
            destination,
        )

        # Refresh the tender list so the newly processed
        # tender can appear in the Select Tender dropdown.
        refresh_tenders()

        return {
            "message": (
                f"Tender added successfully: "
                f"{result['new_chunks']} new chunks indexed. "
                f"FAISS now contains "
                f"{result['final_vectors']} vectors."
            ),
            "records": result["records"],
            "new_chunks": result["new_chunks"],
            "final_vectors": result["final_vectors"],
            "tenders": [
                {
                    "tender_id": tender_id,
                    **item,
                }
                for tender_id, item in core.TENDERS.items()
            ],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Tender processing failed. "
                "Check backend logs. "
                f"{str(exc)[-1500:]}"
            ),
        ) from exc