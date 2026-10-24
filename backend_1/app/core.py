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

PRODUCTION_FAISS = PROCESSED_DIR / "vector_store" / "faiss.index"

UPLOAD_WORK_DIR = PROCESSED_DIR / "upload_work"

BACKUP_DIR = PROCESSED_DIR / "backups"

PIPELINE_SCRIPTS = {
    "layout": PROJECT_ROOT / "src" / "processing" / "layout_detector.py",
    "sections": PROJECT_ROOT / "src" / "processing" / "section_detector.py",
    "entities": PROJECT_ROOT / "src" / "entity_extraction" / "gliner_extractor.py",
    "metadata": PROJECT_ROOT / "src" / "metadata_builder.py",
    "chunks": PROJECT_ROOT / "src" / "chunking" / "chunk_documents.py",
    "embeddings": PROJECT_ROOT / "src" / "embeddings" / "generate_embeddings.py",
    "incremental": PROJECT_ROOT / "src" / "pipeline" / "incremental_tender_pipeline.py",
}

def run_pipeline_command(command, stage_name):
    """Run one pipeline stage and raise a useful error if it fails."""
    logger.info("Starting pipeline stage: %s", stage_name)
    result = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "No output").strip()
        logger.error("Pipeline stage %s failed with exit code %s", stage_name, result.returncode)
        raise RuntimeError(
            f"{stage_name} failed.\n\n{detail[-6000:]}"
        )

    logger.info("Pipeline stage completed: %s", stage_name)
    return result.stdout

def normalize_lookup(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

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
    """Force the retriever to reload the newly committed artifacts."""
    try:
        import src.retrieval.retriever as retriever_module

        retriever_module._CHUNKS = None
        retriever_module._MAPPING = None
        retriever_module._FAISS_INDEX = None

        print(
            "[DEBUG] Retriever cache cleared after tender indexing."
        )

    except Exception as exc:
        raise RuntimeError(
            f"Tender was indexed, but retriever refresh failed: {exc}"
        ) from exc

def commit_incremental_artifacts(staging_dir):
    """Back up and replace production artifacts only after validation succeeds."""
    source_files = {
        "chunks": staging_dir / "chunks.json",
        "mapping": staging_dir / "chunk_mapping.json",
        "embeddings": staging_dir / "embeddings.npy",
        "faiss": staging_dir / "faiss.index",
    }

    missing = [str(path) for path in source_files.values() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Incremental pipeline completed without all expected artifacts:\n"
            + "\n".join(missing)
        )

    for path in (
        PRODUCTION_CHUNKS,
        PRODUCTION_MAPPING,
        PRODUCTION_EMBEDDINGS,
        PRODUCTION_FAISS,
    ):
        if not path.is_file():
            raise RuntimeError(f"Production artifact is missing: {path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = BACKUP_DIR / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    for path in (
        PRODUCTION_CHUNKS,
        PRODUCTION_MAPPING,
        PRODUCTION_EMBEDDINGS,
        PRODUCTION_FAISS,
    ):
        shutil.copy2(path, backup_dir / path.name)

    replacements = [
        (source_files["chunks"], PRODUCTION_CHUNKS),
        (source_files["mapping"], PRODUCTION_MAPPING),
        (source_files["embeddings"], PRODUCTION_EMBEDDINGS),
        (source_files["faiss"], PRODUCTION_FAISS),
    ]

    try:
        for source, destination in replacements:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    except Exception:
        # Restore the previous production state if the commit itself fails.
        for path in (
            PRODUCTION_CHUNKS,
            PRODUCTION_MAPPING,
            PRODUCTION_EMBEDDINGS,
            PRODUCTION_FAISS,
        ):
            backup = backup_dir / path.name
            if backup.exists():
                shutil.copy2(backup, path)
        raise

    return backup_dir

def process_uploaded_tender(pdf_path):
    """
    Process ONLY the newly uploaded PDF and incrementally append its vectors.

    All intermediate files live in a private staging directory. Production
    artifacts are replaced only after the incremental pipeline validates.
    """
    logger.info("Starting uploaded tender processing")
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

    # Verify all production inputs before starting.
    required_production = [
        PRODUCTION_CHUNKS,
        PRODUCTION_MAPPING,
        PRODUCTION_EMBEDDINGS,
        PRODUCTION_FAISS,
    ]
    missing = [str(p) for p in required_production if not p.is_file()]
    if missing:
        raise RuntimeError(
            "Cannot perform incremental indexing because these production "
            "artifacts are missing:\n" + "\n".join(missing)
        )

    try:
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
        if not layout_file.is_file():
            raise RuntimeError(f"Layout output was not created: {layout_file}")

        # 2. Section detection -- creates stable tender_GEM_... IDs.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["sections"]),
                "--input", str(layout_file),
                "--output", str(sections_file),
            ],
            "Section detection",
        )

        # 3. GLiNER.
        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["entities"]),
                "--input", str(sections_file),
                "--output", str(entities_file),
            ],
            "Entity extraction",
        )

        # 4. Metadata.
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

        # 7. Incrementally append to the existing production index.
        incremental_dir.mkdir(parents=True, exist_ok=True)
        output_chunks = incremental_dir / "chunks.json"
        output_mapping = incremental_dir / "chunk_mapping.json"
        output_embeddings = incremental_dir / "embeddings.npy"
        output_faiss = incremental_dir / "faiss.index"

        run_pipeline_command(
            [
                sys.executable,
                str(PIPELINE_SCRIPTS["incremental"]),
                "--existing-chunks", str(PRODUCTION_CHUNKS),
                "--existing-mapping", str(PRODUCTION_MAPPING),
                "--existing-embeddings", str(PRODUCTION_EMBEDDINGS),
                "--existing-faiss", str(PRODUCTION_FAISS),
                "--new-chunks", str(chunks_file),
                "--new-mapping", str(new_mapping_file),
                "--new-embeddings", str(new_embeddings_file),
                "--output-chunks", str(output_chunks),
                "--output-mapping", str(output_mapping),
                "--output-embeddings", str(output_embeddings),
                "--output-faiss", str(output_faiss),
            ],
            "Incremental FAISS update",
        )

        # 8. Validate the generated combined artifacts before committing.
        final_chunks = read_chunks_file(output_chunks)
        if not final_chunks:
            raise RuntimeError("Final incremental chunks.json is empty.")

        import numpy as np
        import faiss

        final_embeddings = np.load(output_embeddings)
        final_index = faiss.read_index(str(output_faiss))

        if len(final_chunks) != len(final_embeddings):
            raise RuntimeError(
                f"Final count mismatch: {len(final_chunks)} chunks vs "
                f"{len(final_embeddings)} embeddings."
            )

        if len(final_chunks) != final_index.ntotal:
            raise RuntimeError(
                f"Final count mismatch: {len(final_chunks)} chunks vs "
                f"{final_index.ntotal} FAISS vectors."
            )

        # 9. Validate records from the NEW chunks before changing production.
        # This prevents a missing/unrecognized bid ID from committing FAISS files.
        new_chunks = read_chunks_file(chunks_file)
        records = extract_tender_records_from_chunks(new_chunks)
        if not records:
            # Keep the staged run for diagnosis; production artifacts are untouched.
            raise RuntimeError(
                "No GeM bid number could be extracted from the newly generated "
                f"chunks at {chunks_file}. Production artifacts were not changed. "
                "Inspect this staged chunks.json and confirm the bid number is "
                "present in the PDF text or chunk metadata."
            )

        for record in records:
            record["pdf_path"] = str(pdf_path)

        # 10. Commit only after the combined index AND the tender record validate.
        backup_dir = commit_incremental_artifacts(incremental_dir)

        # 11. Update the existing tender database from the validated new records.
        save_tender_records(records)
        refresh_retriever_cache()
        logger.info(
            "Uploaded tender processing completed: %d tender record(s), "
            "%d new chunk(s), %d total chunk(s), %d FAISS vector(s)",
            len(records), len(read_chunks_file(chunks_file)),
            len(final_chunks), int(final_index.ntotal)
        )

        return {
            "records": records,
            "new_chunks": len(read_chunks_file(chunks_file)),
            "final_chunks": len(final_chunks),
            "final_vectors": int(final_index.ntotal),
            "backup_dir": str(backup_dir),
            "staging_dir": str(staging_root),
        }

    except Exception:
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
