from __future__ import annotations

import secrets
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field
from starlette.concurrency import run_in_threadpool

from . import core

app = FastAPI(title="TenderIQ API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lightweight in-memory bearer sessions; users remain stored in the existing SQLite DB.
SESSIONS: dict[str, dict] = {}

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

def current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Please log in.")
    token = authorization.removeprefix("Bearer ").strip()
    user = SESSIONS.get(token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    return user

def public_user(user):
    return {"id": user["id"], "name": user["name"], "email": user["email"]}

def refresh_tenders():
    core.TENDERS = core.load_tenders_from_database()
    return core.TENDERS

@app.get("/api/health")
def health():
    return {"ok": True, "service": "TenderIQ API"}

@app.post("/api/auth/signup")
def signup(body: SignupBody):
    ok, message = core.create_user(body.name, body.email, body.password)
    if not ok:
        raise HTTPException(status_code=409, detail=message)
    return {"message": message}

@app.post("/api/auth/login")
def login(body: LoginBody):
    user = core.authenticate_user(body.email, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = user
    return {"token": token, "user": public_user(user)}

@app.post("/api/auth/logout")
def logout(user=Depends(current_user), authorization: Optional[str] = Header(default=None)):
    token = authorization.removeprefix("Bearer ").strip()
    SESSIONS.pop(token, None)
    return {"message": "Logged out."}

@app.get("/api/me")
def me(user=Depends(current_user)):
    return {"user": public_user(user)}

@app.get("/api/tenders")
def get_tenders(user=Depends(current_user)):
    tenders = refresh_tenders()
    return {"tenders": [
        {"tender_id": tid, **item}
        for tid, item in tenders.items()
    ]}

@app.post("/api/chat")
async def chat(body: ChatBody, user=Depends(current_user)):
    tenders = refresh_tenders()
    if body.tender_id not in tenders:
        raise HTTPException(status_code=404, detail="Selected tender was not found.")
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")
    full_question = f"{question} for {body.tender_id}"
    try:
        result = await run_in_threadpool(core.answer_question, full_question)
        answer = result.get("answer") or "I couldn't find an answer in the selected tender document."
        return {"answer": answer}
    except Exception:
        return {"answer": "Sorry, I couldn't process your question right now. Please try again."}

@app.get("/api/notifications")
def notifications(user=Depends(current_user)):
    rows = core.check_and_create_notifications(user["id"])
    return {"notifications": [
        {"id": r[0], "tender_id": r[1], "type": r[2], "message": r[3],
         "created_at": r[4], "is_read": bool(r[5])}
        for r in rows
    ]}

@app.post("/api/notifications/read-all")
def read_all_notifications(user=Depends(current_user)):
    core.mark_all_notifications_read(user["id"])
    return {"message": "Notifications marked as read."}

@app.post("/api/tenders/upload")
async def upload_tender(file: UploadFile = File(...), user=Depends(current_user)):
    filename = Path(file.filename or "").name
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    upload_dir = core.PROJECT_ROOT / "data" / "raw"
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / filename
    if destination.exists():
        raise HTTPException(status_code=409, detail=f"'{filename}' already exists in the upload folder. Please use a different filename.")
    content = await file.read()
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="The uploaded file does not appear to be a valid PDF.")
    destination.write_bytes(content)
    try:
        result = await run_in_threadpool(core.process_uploaded_tender, destination)
        refresh_tenders()
        return {
            "message": f"Tender added successfully: {result['new_chunks']} new chunks indexed. FAISS now contains {result['final_vectors']} vectors.",
            "records": result["records"],
            "new_chunks": result["new_chunks"],
            "final_vectors": result["final_vectors"],
            "tenders": [{"tender_id": tid, **item} for tid, item in core.TENDERS.items()],
        }
    except Exception as exc:
        # Keep uploaded source and staging logs for diagnosis, matching existing pipeline behavior.
        raise HTTPException(status_code=500, detail=f"Tender processing failed. Check backend logs. {str(exc)[-1500:]}")

