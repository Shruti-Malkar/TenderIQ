import sys

from pathlib import Path

import sqlite3

import hashlib

import secrets

import json

import re

import shutil

import subprocess

import tempfile

from datetime import date, datetime

from .logging_config import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUTH_DB = PROJECT_ROOT / "data" / "users.db"

def init_auth_db():
    """Create the users table if it does not already exist."""
    logger.info("Initializing authentication database")
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()
    logger.info("Authentication database initialized")

def hash_password(password, salt=None):
    """Hash a password using PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000
    ).hex()

    return password_hash, salt

def create_user(name, email, password):
    """Create a new user."""
    email = email.strip().lower()
    logger.info("Creating user account")

    password_hash, salt = hash_password(password)

    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO users
            (name, email, password_hash, salt)
            VALUES (?, ?, ?, ?)
            """,
            (name.strip(), email, password_hash, salt)
        )

        conn.commit()
        logger.info("User account created successfully")
        return True, "Account created successfully."

    except sqlite3.IntegrityError:
        logger.warning("User account creation rejected: duplicate email")
        return False, "An account with this email already exists."

    finally:
        conn.close()

def authenticate_user(email, password):
    """Authenticate a user and return basic user information."""
    email = email.strip().lower()

    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, name, email, password_hash, salt
        FROM users
        WHERE email = ?
        """,
        (email,)
    )

    user = cursor.fetchone()
    conn.close()

    if user is None:
        return None

    user_id, name, email, stored_hash, salt = user

    password_hash, _ = hash_password(password, salt)

    if secrets.compare_digest(password_hash, stored_hash):
        logger.info("User authentication successful")
        return {
            "id": user_id,
            "name": name,
            "email": email
        }

    logger.warning("User authentication failed")
    return None

NOTIFICATION_REMINDER_DAYS = [7, 3, 1, 0]

def init_notification_db():
    """Create tender and notification tables in the same SQLite DB."""
    logger.info("Initializing notification database")
    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tenders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tender_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            ministry TEXT,
            closing_date TEXT,
            pdf_path TEXT
        )
    """)

    

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            tender_id TEXT NOT NULL,
            notification_type TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            is_read INTEGER DEFAULT 0,
            UNIQUE(user_id, tender_id, notification_type)
        )
    """)

    # Extra e-mail recipients added by registered users. They receive the
    # same bid-closing reminder e-mails as registered users.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS notification_recipients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            added_by_user_id INTEGER NOT NULL,
            name TEXT,
            email TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(added_by_user_id, email)
        )
    """)

    conn.commit()
    conn.close()
    logger.info("Notification database initialized")

def sync_tenders_to_database():
    """Store the currently configured tender metadata."""
    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    for tender_id, tender in TENDERS.items():
        cursor.execute("""
            INSERT INTO tenders
            (tender_id, name, ministry, closing_date, pdf_path)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tender_id) DO UPDATE SET
                name = excluded.name,
                ministry = excluded.ministry,
                closing_date = CASE
                    WHEN excluded.closing_date IS NOT NULL
                         AND excluded.closing_date != ''
                    THEN excluded.closing_date
                    ELSE tenders.closing_date
                END,
                pdf_path = CASE
                    WHEN excluded.pdf_path IS NOT NULL
                         AND excluded.pdf_path != ''
                    THEN excluded.pdf_path
                    ELSE tenders.pdf_path
                END
        """, (
            tender_id,
            tender["name"],
            tender["ministry"],
            tender.get("closing_date"),
            tender.get("pdf_path")
        ))

    conn.commit()
    conn.close()

def get_notification_type(days_left):
    """Return the reminder milestone for the given number of days."""
    if days_left == 7:
        return "7_day"

    if days_left == 3:
        return "3_day"

    if days_left == 1:
        return "1_day"

    if days_left == 0:
        return "closing_today"

    return None

def check_and_create_notifications(user_id):
    """Create due reminders and return only notifications for active tenders.

    Notifications are stored separately from tender records, so remove stale
    notifications when their tender has been removed from the active tender
    list or its closing date has passed.
    """
    logger.info("Checking tender notifications")
    from datetime import date, datetime

    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    # TENDERS is loaded from the production chunks file during core startup.
    # Its keys are the GeM bid numbers that are still active in the system.
    active_tender_ids = set(TENDERS.keys())

    # Purge notifications whose tender no longer exists in the active set.
    # If the active set is empty, avoid deleting everything blindly: it can
    # also mean the production chunks file could not be loaded.
    if active_tender_ids:
        placeholders = ",".join("?" for _ in active_tender_ids)
        cursor.execute(
            f"DELETE FROM notifications WHERE tender_id NOT IN ({placeholders})",
            tuple(active_tender_ids),
        )

    cursor.execute("""
        SELECT tender_id, name, closing_date
        FROM tenders
        WHERE closing_date IS NOT NULL
          AND closing_date != ''
    """)
    database_tenders = cursor.fetchall()

    # Only create notifications for tenders that remain active.
    tenders = [
        row for row in database_tenders
        if row[0] in active_tender_ids
    ]

    today = date.today()

    for tender_id, tender_name, closing_date in tenders:
        try:
            closing = datetime.strptime(str(closing_date).strip(), "%Y-%m-%d").date()
        except (TypeError, ValueError):
            continue

        days_left = (closing - today).days

        # Remove all existing reminders for a tender whose closing date passed.
        if days_left < 0:
            cursor.execute(
                "DELETE FROM notifications WHERE tender_id = ?",
                (tender_id,),
            )
            continue

        notification_type = get_notification_type(days_left)
        if notification_type is None:
            continue

        if days_left == 0:
            message = f"🚨 {tender_id} — {tender_name} closes TODAY."
        elif days_left == 1:
            message = f"⚠️ {tender_id} — {tender_name} closes TOMORROW."
        else:
            message = f"⚠️ {tender_id} — {tender_name} closes in {days_left} days."

        cursor.execute("""
            INSERT OR IGNORE INTO notifications
            (
                user_id,
                tender_id,
                notification_type,
                message,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            tender_id,
            notification_type,
            message,
            datetime.now().isoformat(timespec="seconds")
        ))

    # Commit both new reminders and stale/expired notification deletions.
    conn.commit()

    cursor.execute("""
        SELECT
            id,
            tender_id,
            notification_type,
            message,
            created_at,
            is_read
        FROM notifications
        WHERE user_id = ?
        ORDER BY is_read ASC, datetime(created_at) DESC
    """, (user_id,))

    notifications = cursor.fetchall()
    conn.close()
    logger.info("Tender notification check completed")

    return notifications

def mark_all_notifications_read(user_id):
    conn = sqlite3.connect(AUTH_DB)

    conn.execute("""
        UPDATE notifications
        SET is_read = 1
        WHERE user_id = ?
    """, (user_id,))

    conn.commit()
    conn.close()

def get_unread_notification_count(user_id):
    conn = sqlite3.connect(AUTH_DB)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM notifications
        WHERE user_id = ? AND is_read = 0
    """, (user_id,))

    count = cursor.fetchone()[0]

    conn.close()

    return count

# ------------------------------------------------------------
# Extra notification recipients (e-mail only)
# ------------------------------------------------------------

def list_notification_recipients(user_id):
    """Return the recipients added by this user, newest first."""
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("""
            SELECT id, name, email, created_at
            FROM notification_recipients
            WHERE added_by_user_id = ?
            ORDER BY id DESC
        """, (user_id,)).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

def add_notification_recipient(user_id, name, email):
    """Add a reminder recipient. Returns (ok, message, recipient_or_None)."""
    email = (email or "").strip().lower()
    name = (name or "").strip()

    if not email:
        return False, "Recipient email is required.", None

    conn = sqlite3.connect(AUTH_DB)
    try:
        # Check 1: the email must not belong to a registered user
        # (registered users already receive reminders).
        registered = conn.execute("""
            SELECT 1 FROM users
            WHERE LOWER(TRIM(email)) = ?
            LIMIT 1
        """, (email,)).fetchone()
        if registered:
            return False, (
                "This email belongs to a registered user, "
                "who already receives reminders."
            ), None

        # Check 2: the email must not already exist as a recipient
        # (added by this user or by any other user).
        existing = conn.execute("""
            SELECT 1 FROM notification_recipients
            WHERE LOWER(TRIM(email)) = ?
            LIMIT 1
        """, (email,)).fetchone()
        if existing:
            return False, "This email address is already added as a recipient.", None

        cursor = conn.execute("""
            INSERT INTO notification_recipients
                (added_by_user_id, name, email, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            user_id, name, email,
            datetime.now().isoformat(timespec="seconds"),
        ))
        conn.commit()
        logger.info("Notification recipient added by user_id=%s", user_id)
        return True, "Recipient added successfully.", {
            "id": cursor.lastrowid,
            "name": name,
            "email": email,
        }
    except sqlite3.IntegrityError:
        return False, "This email address is already added as a recipient.", None
    finally:
        conn.close()

def delete_notification_recipient(user_id, recipient_id):
    """Delete one recipient, only if it was added by this user."""
    conn = sqlite3.connect(AUTH_DB)
    try:
        cursor = conn.execute("""
            DELETE FROM notification_recipients
            WHERE id = ? AND added_by_user_id = ?
        """, (recipient_id, user_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag import answer_question

TENDERS = {
    "GEM/2026/B/7442665": {
        "name": "Development Of Laser Proximity Fuze (LPF) for Underwater Application",
        "ministry": "Ministry of Defence",
        # Leave None here if the date is not hardcoded; the database value is preserved.
        "closing_date": None,
    },

    "GEM/2026/B/7473513": {
        "name": "DRONE BASED DUAL CHANNEL TELEMETRY SYSTEM",
        "ministry": "Ministry of Defence",
        # Leave None here if the date is not hardcoded; the database value is preserved.
        "closing_date": None,
    },

    "GEM/2026/B/7525405": {
        "name": "Custom Bid for Services - Supply, Installation and commissioning of Machine Condition Monitoring System (MCMS)",
        "ministry": "Ministry of Petroleum and Natural Gas",
        # Leave None here if the date is not hardcoded; the database value is preserved.
        "closing_date": None,
    },

    "GEM/2026/B/7611355": {
        "name": "Centralized Information Retention Retrieval and Control Unit System (CIRRCUS)",
        "ministry": "Ministry of Defence",
        "closing_date": None,
    },
}

CHUNKS_JSON_CANDIDATES = [
    # The canonical production file used by retrieval and cleanup.
    PROJECT_ROOT / "data" / "processed" / "chunks" / "chunks.json",
    PROJECT_ROOT / "data" / "processed" / "chunks.json",
    PROJECT_ROOT / "data" / "chunks.json",
    PROJECT_ROOT / "chunks.json",
]

def find_chunks_json():
    """Find the project's chunks.json file."""
    for path in CHUNKS_JSON_CANDIDATES:
        if path.is_file():
            return path

    # Fallback: search the project tree, while ignoring virtual environments.
    ignored_dirs = {".git", ".venv", "venv", "env", "__pycache__", ".streamlit"}
    try:
        for path in PROJECT_ROOT.rglob("chunks.json"):
            if any(part in ignored_dirs for part in path.parts):
                continue
            if path.is_file():
                return path
    except OSError:
        pass

    return None

def normalize_field_name(value):
    """Normalize a structured field name for reliable matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

def parse_bid_end_date(value):
    """Convert a tender bid-end value into YYYY-MM-DD."""
    if value is None:
        return None

    value = str(value).strip()
    if not value:
        return None

    formats = [
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    # Last-resort extraction if the value contains extra text.
    match = re.search(
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{4})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?",
        value,
    )
    if match:
        raw_date = match.group(1)
        for fmt in ("%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(raw_date, fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass

    return None

def extract_bid_end_dates_from_chunks(chunks_path):
    """
    Read chunks.json and build:
        {bid_number: closing_date_in_YYYY_MM_DD}

    The primary source is structured_fields, where the pipeline stores
    "Bid End Date/Time". A text fallback is included for robustness.
    """
    with open(chunks_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        chunks = data.get("chunks", [])
        if not chunks and isinstance(data.get("data"), list):
            chunks = data["data"]
    elif isinstance(data, list):
        chunks = data
    else:
        chunks = []

    if not isinstance(chunks, list):
        return {}

    bid_end_dates = {}

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        bid_number = str(
            chunk.get("bid_number")
            or chunk.get("tender_id")
            or ""
        ).strip()

        # --------------------------------------------------------
        # 1. Preferred source: structured_fields
        # --------------------------------------------------------
        structured_fields = chunk.get("structured_fields", [])
        if isinstance(structured_fields, dict):
            structured_fields = [structured_fields]

        for field in structured_fields:
            if not isinstance(field, dict):
                continue

            field_name = normalize_field_name(
                field.get("normalized_field") or field.get("field")
            )

            if field_name != "bid end date time":
                continue

            closing_date = parse_bid_end_date(field.get("value"))
            if closing_date:
                bid_end_dates[bid_number] = closing_date
                break

        if bid_number in bid_end_dates:
            continue

        # --------------------------------------------------------
        # 2. Fallback: read the chunk text
        # --------------------------------------------------------
        text = str(chunk.get("text") or "")
        match = re.search(
            r"Bid\s+End\s+Date/Time\s*[|:]\s*"
            r"(\d{1,2}[-/]\d{1,2}[-/]\d{4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?)",
            text,
            flags=re.IGNORECASE,
        )

        if match:
            closing_date = parse_bid_end_date(match.group(1))
            if closing_date:
                bid_end_dates[bid_number] = closing_date

    return bid_end_dates

def update_closing_dates_from_chunks():
    """Sync extracted Bid End Date/Time values into users.db."""
    chunks_path = find_chunks_json()

    if chunks_path is None:
        logger.warning("chunks.json not found. Closing dates were not updated.")
        return {}

    try:
        bid_end_dates = extract_bid_end_dates_from_chunks(chunks_path)
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Could not read chunks.json while updating closing dates")
        return {}

    if not bid_end_dates:
        logger.warning("No Bid End Date/Time values found in %s", chunks_path)
        return {}

    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    updated = {}
    for bid_number, closing_date in bid_end_dates.items():
        cursor.execute(
            """
            UPDATE tenders
            SET closing_date = ?
            WHERE tender_id = ?
            """,
            (closing_date, bid_number),
        )

        if cursor.rowcount > 0:
            updated[bid_number] = closing_date

    conn.commit()
    conn.close()

    logger.info("Closing-date source: %s", chunks_path)
    for bid_number, closing_date in updated.items():
        logger.info("Updated closing date for tender %s", bid_number)

    return updated

def load_tenders_from_database():
    """
    Load only tender records whose bid IDs still exist in the production
    chunks.json file. Stale database rows are kept (not deleted), but they
    are excluded from the Select Tender dropdown.
    """
    # Read the database records first. These are the IDs the selector may show.
    conn = sqlite3.connect(AUTH_DB)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT tender_id, name, ministry, closing_date, pdf_path
            FROM tenders
            ORDER BY id ASC
        """)
        rows = cursor.fetchall()
    finally:
        conn.close()

    chunks_path = find_chunks_json()
    if chunks_path is None:
        # Fail closed: do not show stale tenders if the source of truth is missing.
        logger.warning(
            "chunks.json was not found. The tender selector will be empty "
            "rather than showing stale records."
        )
        return {}

    try:
        with open(chunks_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        # Fail closed rather than returning every database row.
        logger.exception(
            "Could not read %s. The tender selector will be empty rather "
            "than showing stale records.", chunks_path
        )
        return {}

    if isinstance(data, dict):
        chunks = data.get("chunks", [])
        if not chunks and isinstance(data.get("data"), list):
            chunks = data["data"]
    elif isinstance(data, list):
        chunks = data
    else:
        chunks = []

    if not isinstance(chunks, list):
        logger.error("Invalid chunks.json structure at %s", chunks_path)
        return {}

    # Build the set of bid IDs actually represented in the production chunks.
    # Direct fields are preferred; a regex fallback supports chunks where the
    # GeM bid ID appears inside source metadata or another text field.
    available_tender_ids = set()
    bid_id_pattern = re.compile(r"GEM/\d{4}/B/\d+", re.IGNORECASE)

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        for key in ("bid_number", "tender_id"):
            value = str(chunk.get(key) or "").strip()
            if value:
                available_tender_ids.add(value.casefold())

        source = chunk.get("source")
        if isinstance(source, dict):
            for key in ("document", "filename", "file_name", "source"):
                value = str(source.get(key) or "").strip()
                if value:
                    available_tender_ids.update(
                        match.group(0).casefold()
                        for match in bid_id_pattern.finditer(value)
                    )

        # Fallback for alternative chunk schemas.
        try:
            serialized_chunk = json.dumps(chunk, ensure_ascii=False)
        except (TypeError, ValueError):
            serialized_chunk = ""

        available_tender_ids.update(
            match.group(0).casefold()
            for match in bid_id_pattern.finditer(serialized_chunk)
        )

    tenders = {}
    skipped_count = 0

    for tender_id, name, ministry, closing_date, pdf_path in rows:
        tender_key = str(tender_id or "").strip()
        if not tender_key or tender_key.casefold() not in available_tender_ids:
            skipped_count += 1
            continue

        tenders[tender_key] = {
            "name": name or f"Tender {tender_key}",
            "ministry": ministry or "Not specified",
            "closing_date": closing_date,
            "pdf_path": pdf_path,
        }

    logger.info(
        "Tender selector loaded %d active/documented tenders from %s; "
        "excluded %d stale database rows.",
        len(tenders), chunks_path, skipped_count
    )
    return tenders

def tender_display(tender_id):
    """
    Returns the complete tender display text.
    """
    return f"{tender_id} — {TENDERS[tender_id]['name']}"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PRODUCTION_CHUNKS = PROCESSED_DIR / "chunks" / "chunks.json"

PRODUCTION_MAPPING = PROCESSED_DIR / "embeddings" / "chunk_mapping.json"

PRODUCTION_EMBEDDINGS = PROCESSED_DIR / "embeddings" / "embeddings.npy"


UPLOAD_WORK_DIR = PROCESSED_DIR / "upload_work"

BACKUP_DIR = PROCESSED_DIR / "backups"

PIPELINE_SCRIPTS = {
    "layout": PROJECT_ROOT / "src" / "processing" / "layout_detector.py",
    "sections": PROJECT_ROOT / "src" / "processing" / "section_detector.py",
    "entities": PROJECT_ROOT / "src" / "entity_extraction" / "gliner_extractor.py",
    "metadata": PROJECT_ROOT / "src" / "metadata_builder.py",
    "chunks": PROJECT_ROOT / "src" / "chunking" / "chunk_documents.py",
    "embeddings": PROJECT_ROOT / "src" / "embeddings" / "generate_embeddings.py",
}


def run_pipeline_command(command, stage_name):
    """Run one pipeline stage with a maximum execution time."""
    logger.info("Starting pipeline stage: %s", stage_name)

    print(f"CORE TRACE: Stage START: {stage_name}", flush=True)
    print(f"CORE TRACE: Command: {command}", flush=True)

    try:
        result = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=1500,  # 25 minutes
        )

    except subprocess.TimeoutExpired:
        error_message = (
            f"{stage_name} exceeded the 25-minute processing limit. "
            "The subprocess was terminated."
        )

        logger.error(error_message)
        print(f"CORE TRACE: TIMEOUT: {error_message}", flush=True)

        raise RuntimeError(error_message)

    print(
        f"CORE TRACE: Stage PROCESS RETURNED: {stage_name}; "
        f"exit_code={result.returncode}; "
        f"stdout_chars={len(result.stdout or '')}; "
        f"stderr_chars={len(result.stderr or '')}",
        flush=True,
    )

    if result.stdout:
        print(
            f"CORE TRACE: {stage_name} STDOUT (last 4000 chars):\n"
            f"{result.stdout[-4000:]}",
            flush=True,
        )

    if result.stderr:
        print(
            f"CORE TRACE: {stage_name} STDERR (last 4000 chars):\n"
            f"{result.stderr[-4000:]}",
            flush=True,
        )

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "No output").strip()

        logger.error(
            "Pipeline stage %s failed with exit code %s",
            stage_name,
            result.returncode,
        )

        raise RuntimeError(
            f"{stage_name} failed.\n\n{detail[-6000:]}"
        )

    logger.info("Pipeline stage completed: %s", stage_name)

    print(
        f"CORE TRACE: Stage COMPLETE: {stage_name}",
        flush=True,
    )

    return result.stdout


def get_structured_value(chunk, wanted_fields):
    """Get a value from a chunk's structured_fields."""
    wanted = {normalize_lookup(x) for x in wanted_fields}
    fields = chunk.get("structured_fields", [])

    if isinstance(fields, dict):
        fields = [fields]

    for field in fields:
        if not isinstance(field, dict):
            continue

        field_name = normalize_lookup(
            field.get("normalized_field") or field.get("field")
        )

        if field_name in wanted:
            value = str(field.get("value") or "").strip()
            if value:
                return value

    return None

def extract_tender_records_from_chunks(chunks):
    """Build tender records, tolerating the different bid-ID fields used by pipeline stages.

    Some chunking stages preserve ``bid_number``; others keep the GeM ID in
    metadata, text, or a ``tender_id`` field. Search those representations so
    a valid uploaded tender is not rejected solely because a field was renamed.
    """
    records = {}
    bid_pattern = re.compile(r"\bGEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+\b", re.IGNORECASE)

    def find_bid(value):
        if isinstance(value, dict):
            # Prefer explicit ID fields, then inspect nested metadata/content.
            for key in ("bid_number", "tender_id", "bid_id", "bid_no", "bid_number_text"):
                candidate = value.get(key)
                if isinstance(candidate, str):
                    match = bid_pattern.search(candidate)
                    if match:
                        return match.group(0).upper()
            for nested in value.values():
                found = find_bid(nested)
                if found:
                    return found
        elif isinstance(value, (list, tuple)):
            for nested in value:
                found = find_bid(nested)
                if found:
                    return found
        elif isinstance(value, str):
            match = bid_pattern.search(value)
            if match:
                return match.group(0).upper()
        return None

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        bid = find_bid(chunk)
        if not bid:
            continue

        record = records.setdefault(
            bid,
            {
                "tender_id": bid,
                "name": None,
                "ministry": None,
                "closing_date": None,
                "pdf_path": None,
            },
        )

        item_category = get_structured_value(
            chunk,
            ["Item Category", "Item Name", "Product Name"],
        )
        if item_category and not record["name"]:
            record["name"] = item_category

        ministry = get_structured_value(
            chunk,
            ["Ministry/State Name", "Ministry Name", "Ministry"],
        )
        if ministry and not record["ministry"]:
            record["ministry"] = ministry

        closing = get_structured_value(
            chunk,
            ["Bid End Date/Time", "Bid End Date Time", "Bid End Date"],
        )
        parsed = parse_bid_end_date(closing)
        if parsed and not record["closing_date"]:
            record["closing_date"] = parsed

    return list(records.values())

def save_tender_records(records):
    """Insert/update uploaded tender records in the existing notification DB."""
    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    for record in records:
        cursor.execute(
            """
            INSERT INTO tenders
                (tender_id, name, ministry, closing_date, pdf_path)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tender_id) DO UPDATE SET
                name = CASE
                    WHEN excluded.name IS NOT NULL AND excluded.name != ''
                    THEN excluded.name
                    ELSE tenders.name
                END,
                ministry = CASE
                    WHEN excluded.ministry IS NOT NULL AND excluded.ministry != ''
                    THEN excluded.ministry
                    ELSE tenders.ministry
                END,
                closing_date = CASE
                    WHEN excluded.closing_date IS NOT NULL AND excluded.closing_date != ''
                    THEN excluded.closing_date
                    ELSE tenders.closing_date
                END,
                pdf_path = CASE
                    WHEN excluded.pdf_path IS NOT NULL AND excluded.pdf_path != ''
                    THEN excluded.pdf_path
                    ELSE tenders.pdf_path
                END
            """,
            (
                record["tender_id"],
                record["name"] or f"Tender {record['tender_id']}",
                record["ministry"] or "Not specified",
                record["closing_date"],
                record["pdf_path"],
            ),
        )

    conn.commit()
    conn.close()


def refresh_retriever_cache():
    """Clear file-backed retriever caches after a ChromaDB ingestion."""
    try:
        import src.retrieval.retriever as retriever_module

        retriever_module._CHUNKS = None
        retriever_module._CHUNKS_MTIME = None
        retriever_module._MAPPING = None

        logger.info("Retriever caches cleared after ChromaDB tender indexing.")
    except Exception as exc:
        raise RuntimeError(
            f"Tender was indexed, but retriever refresh failed: {exc}"
        ) from exc


def _load_json_file(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json_file(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.flush()


def _resolve_chunk_bid_number(chunk):
    """Resolve the GeM bid number used by ChromaDB's metadata filter."""
    for key in ("bid_number", "bid_id", "bid_no"):
        value = str(chunk.get(key) or "").strip().upper()
        if re.search(r"GEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+", value, re.I):
            match = re.search(r"GEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+", value, re.I)
            return re.sub(r"\s+", "", match.group(0)).upper()

    text_value = " ".join(
        str(chunk.get(key) or "") for key in ("text", "tender_id", "source")
    )
    match = re.search(r"GEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d+", text_value, re.I)
    if match:
        return re.sub(r"\s+", "", match.group(0)).upper()
    return ""


def _chroma_metadata(chunk, vector_index):
    """Create Chroma-compatible scalar metadata for one tender chunk."""
    metadata = {"vector_index": int(vector_index)}
    for field in (
        "tender_id", "bid_number", "section_id", "section_title",
        "subsection_id", "subsection_title", "page_start", "page_end",
        "word_count",
    ):
        value = chunk.get(field)
        if isinstance(value, (str, int, float, bool)) and value is not None:
            metadata[field] = value

    bid_number = _resolve_chunk_bid_number(chunk)
    if not bid_number:
        raise ValueError(
            f"Cannot determine GeM bid_number for chunk {chunk.get('chunk_id')!r}; "
            "ChromaDB retrieval filters by bid_number."
        )
    metadata["bid_number"] = bid_number
    return metadata


def commit_chroma_artifacts(staging_dir, new_chunks, new_mapping, new_embeddings):
    """Append new chunks to local ChromaDB and aligned source artifacts safely."""
    import numpy as np
    from src.vector_store.chroma_store import get_chroma_collection

    for path in (PRODUCTION_CHUNKS, PRODUCTION_MAPPING, PRODUCTION_EMBEDDINGS):
        if not path.is_file():
            raise RuntimeError(f"Required production artifact is missing: {path}")

    chunks_root = _load_json_file(PRODUCTION_CHUNKS)
    existing_chunks = read_chunks_file(PRODUCTION_CHUNKS)
    existing_mapping = _load_json_file(PRODUCTION_MAPPING)
    existing_embeddings = np.load(PRODUCTION_EMBEDDINGS, allow_pickle=False).astype(
        np.float32, copy=False
    )
    new_embeddings = np.asarray(new_embeddings, dtype=np.float32)

    if not isinstance(existing_mapping, list) or len(existing_mapping) != len(existing_chunks):
        raise RuntimeError("Production chunks.json and chunk_mapping.json are not aligned.")
    if existing_embeddings.ndim != 2 or existing_embeddings.shape[0] != len(existing_chunks):
        raise RuntimeError("Production chunks.json and embeddings.npy are not aligned.")
    if new_embeddings.ndim != 2 or new_embeddings.shape[0] != len(new_chunks):
        raise RuntimeError("New chunks and new embeddings are not aligned.")
    if existing_embeddings.shape[1] != 768 or new_embeddings.shape[1] != 768:
        raise RuntimeError(
            "Embedding dimension must be 768 for the configured Jina model; "
            f"existing={existing_embeddings.shape}, new={new_embeddings.shape}."
        )
    if not np.isfinite(new_embeddings).all():
        raise RuntimeError("New embeddings contain NaN or infinity.")
    if len(new_chunks) != len(new_mapping):
        raise RuntimeError("New chunks and new chunk_mapping.json are not aligned.")

    existing_ids = [str(c.get("chunk_id") or "").strip() for c in existing_chunks]
    new_ids = [str(c.get("chunk_id") or "").strip() for c in new_chunks]
    if any(not item for item in existing_ids + new_ids):
        raise RuntimeError("A chunk is missing chunk_id; refusing to update ChromaDB.")
    if len(existing_ids) != len(set(existing_ids)):
        raise RuntimeError("Duplicate chunk IDs exist in production chunks.json.")
    if len(new_ids) != len(set(new_ids)):
        raise RuntimeError("Duplicate chunk IDs exist in the new tender chunks.")
    collision = set(existing_ids).intersection(new_ids)
    if collision:
        raise RuntimeError(
            "New tender contains chunk IDs already present in production: "
            + ", ".join(sorted(collision)[:10])
        )

    collection = get_chroma_collection()
    if existing_ids:
        # Ensure this local collection contains the active source chunks before appending.
        found_ids = set()
        batch_size = 500
        for offset in range(0, len(existing_ids), batch_size):
            result = collection.get(ids=existing_ids[offset:offset + batch_size], include=[])
            found_ids.update(result.get("ids", []))
        missing_ids = set(existing_ids) - found_ids
        if missing_ids:
            raise RuntimeError(
                f"Local ChromaDB is missing {len(missing_ids)} existing chunk IDs. "
                "No upload changes were committed. Verify the collection/database before retrying."
            )

    already_in_chroma = set()
    for offset in range(0, len(new_ids), 500):
        result = collection.get(ids=new_ids[offset:offset + 500], include=[])
        already_in_chroma.update(result.get("ids", []))
    if already_in_chroma:
        raise RuntimeError(
            "Some new chunk IDs already exist in ChromaDB: "
            + ", ".join(sorted(already_in_chroma)[:10])
        )

    offset = len(existing_chunks)
    shifted_mapping = []
    for index, item in enumerate(new_mapping):
        if not isinstance(item, dict) or item.get("chunk_id") != new_ids[index]:
            raise RuntimeError(f"New mapping/chunk ID mismatch at position {index}.")
        shifted = dict(item)
        shifted["vector_index"] = offset + index
        shifted_mapping.append(shifted)

    combined_chunks = list(existing_chunks) + [dict(chunk) for chunk in new_chunks]
    combined_mapping = [dict(item) for item in existing_mapping] + shifted_mapping
    combined_embeddings = np.concatenate(
        [existing_embeddings, new_embeddings], axis=0
    ).astype(np.float32, copy=False)

    for index, chunk in enumerate(combined_chunks):
        chunk["vector_index"] = index
    for index, item in enumerate(combined_mapping):
        item["vector_index"] = index

    if not (len(combined_chunks) == len(combined_mapping) == combined_embeddings.shape[0]):
        raise RuntimeError("Combined chunks, mappings, and embeddings are not aligned.")

    ids, documents, metadatas = [], [], []
    for index, chunk in enumerate(new_chunks):
        chunk_id = new_ids[index]
        document = chunk.get("text")
        if not isinstance(document, str) or not document.strip():
            raise RuntimeError(f"New chunk {chunk_id} has no searchable text.")
        ids.append(chunk_id)
        documents.append(document)
        metadatas.append(_chroma_metadata(chunk, offset + index))

    # Preserve any extra top-level keys in dictionary-form chunks.json.
    if isinstance(chunks_root, dict):
        combined_root = dict(chunks_root)
        if isinstance(combined_root.get("chunks"), list):
            combined_root["chunks"] = combined_chunks
        elif isinstance(combined_root.get("data"), list):
            combined_root["data"] = combined_chunks
        else:
            combined_root["chunks"] = combined_chunks
    else:
        combined_root = combined_chunks

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = BACKUP_DIR / f"chroma_upload_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for path in (PRODUCTION_CHUNKS, PRODUCTION_MAPPING, PRODUCTION_EMBEDDINGS):
        shutil.copy2(path, backup_dir / path.name)

    temp_chunks = PRODUCTION_CHUNKS.with_name(PRODUCTION_CHUNKS.name + ".chroma.tmp")
    temp_mapping = PRODUCTION_MAPPING.with_name(PRODUCTION_MAPPING.name + ".chroma.tmp")
    temp_embeddings = PRODUCTION_EMBEDDINGS.with_name(PRODUCTION_EMBEDDINGS.name + ".chroma.tmp")
    inserted_ids = []
    try:
        _save_json_file(temp_chunks, combined_root)
        _save_json_file(temp_mapping, combined_mapping)
        with temp_embeddings.open("wb") as handle:
            np.save(handle, combined_embeddings)
            handle.flush()

        # Upsert only new records. IDs are pre-validated as absent above.
        for start in range(0, len(ids), 100):
            end = min(start + 100, len(ids))
            # Record the batch before the call so rollback also covers a partially
            # completed upsert if ChromaDB raises during the operation.
            inserted_ids.extend(ids[start:end])
            collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=new_embeddings[start:end].tolist(),
            )

        # Verify every new ID is persisted before publishing the aligned files.
        persisted = set()
        for start in range(0, len(ids), 500):
            result = collection.get(ids=ids[start:start + 500], include=[])
            persisted.update(result.get("ids", []))
        if persisted != set(ids):
            raise RuntimeError("ChromaDB verification failed after inserting new chunks.")
        expected_collection_count = len(combined_chunks)
        actual_collection_count = collection.count()
        if actual_collection_count != expected_collection_count:
            raise RuntimeError(
                "ChromaDB/source artifact count mismatch after insertion: "
                f"collection={actual_collection_count}, source_chunks={expected_collection_count}."
            )

        temp_chunks.replace(PRODUCTION_CHUNKS)
        temp_mapping.replace(PRODUCTION_MAPPING)
        temp_embeddings.replace(PRODUCTION_EMBEDDINGS)
    except Exception:
        # Best-effort rollback of the newly inserted Chroma records and source files.
        if inserted_ids:
            try:
                collection.delete(ids=inserted_ids)
            except Exception:
                logger.exception("Could not roll back newly inserted ChromaDB IDs")
        for path in (PRODUCTION_CHUNKS, PRODUCTION_MAPPING, PRODUCTION_EMBEDDINGS):
            backup = backup_dir / path.name
            if backup.exists():
                shutil.copy2(backup, path)
        for temp_path in (temp_chunks, temp_mapping, temp_embeddings):
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    return backup_dir, len(combined_chunks), collection.count()



def read_chunks_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        chunks = data.get("chunks", [])
    elif isinstance(data, list):
        chunks = data
    else:
        chunks = []

    return chunks if isinstance(chunks, list) else []


def normalize_lookup(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def process_uploaded_tender(pdf_path):
    """
    Process ONLY the newly uploaded PDF and incrementally append its vectors.

    All intermediate files live in a private staging directory. Production
    artifacts are replaced only after the incremental pipeline validates.
    """
    logger.info("Starting uploaded tender processing")
    print(f"CORE TRACE: process_uploaded_tender ENTERED; pdf_path={pdf_path}", flush=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    staging_root = UPLOAD_WORK_DIR / run_id
    layout_dir = staging_root / "layout"
    sections_file = staging_root / "sections" / "sections.json"
    entities_file = staging_root / "entities" / "entities.json"
    metadata_file = staging_root / "metadata" / "tender_metadata.json"
    chunks_file = staging_root / "chunks" / "chunks.json"
    new_mapping_file = staging_root / "embeddings" / "chunk_mapping.json"
    new_embeddings_file = staging_root / "embeddings" / "embeddings.npy"
    incremental_dir = staging_root / "incremental"

    staging_root.mkdir(parents=True, exist_ok=True)
    print(f"CORE TRACE: Staging directory created: {staging_root}", flush=True)

    # Verify the source artifacts required to keep retrieval data aligned.
    required_production = [PRODUCTION_CHUNKS, PRODUCTION_MAPPING, PRODUCTION_EMBEDDINGS]
    missing = [str(path) for path in required_production if not path.is_file()]
    print(f"CORE TRACE: Production artifact check complete; missing={missing}", flush=True)
    if missing:
        raise RuntimeError(
            "Cannot perform ChromaDB incremental indexing because these source "
            "artifacts are missing:\n" + "\n".join(missing)
        )

    try:
        print("CORE TRACE: Entering pipeline stages", flush=True)
        # 1. Layout detection -- NEW PDF ONLY.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["layout"]),
                "--input", str(pdf_path),
                "--output-dir", str(layout_dir),
            ],
            "Layout detection",
        )

        layout_file = layout_dir / "layout_elements.json"
        print(f"CORE TRACE: Layout output check; exists={layout_file.is_file()}; path={layout_file}", flush=True)
        if not layout_file.is_file():
            raise RuntimeError(f"Layout output was not created: {layout_file}")

        # 2. Section detection.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["sections"]),
                "--input", str(layout_file),
                "--output", str(sections_file),
            ],
            "Section detection",
        )

        # 3. GLiNER entity extraction.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["entities"]),
                "--input", str(sections_file),
                "--output", str(entities_file),
            ],
            "Entity extraction",
        )

        # 4. Metadata generation.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["metadata"]),
                "--sections", str(sections_file),
                "--entities", str(entities_file),
                "--output", str(metadata_file),
            ],
            "Metadata generation",
        )

        # 5. Chunk only the new tender.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["chunks"]),
                "--sections", str(sections_file),
                "--metadata", str(metadata_file),
                "--chunks-output", str(chunks_file),
                "--mapping-output", str(new_mapping_file),
            ],
            "Chunking",
        )

        # 6. Generate embeddings only for the new chunks.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["embeddings"]),
                "--chunks", str(chunks_file),
                "--embeddings-output", str(new_embeddings_file),
                "--mapping-output", str(new_mapping_file),
            ],
            "Embedding generation",
        )

        print("CORE TRACE: All subprocess pipeline stages completed; loading chunks/mapping/embeddings", flush=True)
        new_chunks = read_chunks_file(chunks_file)
        print(f"CORE TRACE: Chunks loaded; count={len(new_chunks)}", flush=True)
        new_mapping = _load_json_file(new_mapping_file)
        print(f"CORE TRACE: Mapping loaded; type={type(new_mapping).__name__}; count={len(new_mapping) if isinstance(new_mapping, list) else 'n/a'}", flush=True)
        import numpy as np
        new_embeddings = np.load(new_embeddings_file, allow_pickle=False).astype(
            np.float32, copy=False
        )
        print(f"CORE TRACE: Embeddings loaded; shape={new_embeddings.shape}; dtype={new_embeddings.dtype}", flush=True)
        if not new_chunks:
            raise RuntimeError("The uploaded PDF produced no chunks.")
        if not isinstance(new_mapping, list):
            raise RuntimeError("New chunk_mapping.json must contain a list.")
        if len(new_chunks) != len(new_mapping) or len(new_chunks) != new_embeddings.shape[0]:
            raise RuntimeError(
                "New chunks, mappings, and embeddings have different counts: "
                f"{len(new_chunks)}, {len(new_mapping)}, {new_embeddings.shape[0]}."
            )

        # Validate the new tender's bid number before touching production data.
        print("CORE TRACE: Starting tender record extraction from new chunks", flush=True)
        records = extract_tender_records_from_chunks(new_chunks)
        print(f"CORE TRACE: Tender record extraction complete; records={len(records)}", flush=True)
        if not records:
            raise RuntimeError(
                "No GeM bid number could be extracted from the newly generated chunks. "
                f"Inspect {chunks_file} and confirm the bid number is present."
            )
        for record in records:
            record["pdf_path"] = str(pdf_path)

        # Append the new records to local ChromaDB and aligned source artifacts.
        print("CORE TRACE: Starting ChromaDB commit and production artifact update", flush=True)
        backup_dir, final_chunk_count, chroma_count = commit_chroma_artifacts(
            staging_root, new_chunks, new_mapping, new_embeddings
        )
        print(f"CORE TRACE: ChromaDB commit complete; backup={backup_dir}; chunks={final_chunk_count}; vectors={chroma_count}", flush=True)

        print("CORE TRACE: Starting tender-record database save", flush=True)
        save_tender_records(records)
        print("CORE TRACE: Tender-record database save complete", flush=True)
        print("CORE TRACE: Starting retriever cache refresh", flush=True)
        refresh_retriever_cache()
        print("CORE TRACE: Retriever cache refresh complete", flush=True)
        logger.info(
            "Uploaded tender processing completed using local ChromaDB: "
            "%d tender record(s), %d new chunk(s), %d total source chunk(s), "
            "%d ChromaDB record(s)",
            len(records), len(new_chunks), final_chunk_count, chroma_count,
        )

        print("CORE TRACE: process_uploaded_tender SUCCESS; returning result", flush=True)
        return {
            "records": records,
            "new_chunks": len(new_chunks),
            "final_chunks": final_chunk_count,
            "final_vectors": chroma_count,
            "vector_store": "local_chromadb",
            "backup_dir": str(backup_dir),
            "staging_dir": str(staging_root),
        }

    except Exception:
        print("CORE TRACE: process_uploaded_tender EXCEPTION; see traceback above", flush=True)
        # Keep staging data for diagnosis. Nothing in production is changed
        # before commit_incremental_artifacts() succeeds.
        logger.exception("Uploaded tender processing failed")
        raise

# Initialize persistent databases and synchronize configured tenders.
logger.info("Starting TenderIQ core initialization")
init_auth_db()
init_notification_db()
sync_tenders_to_database()
update_closing_dates_from_chunks()
TENDERS = load_tenders_from_database()
logger.info("TenderIQ core initialization completed")
