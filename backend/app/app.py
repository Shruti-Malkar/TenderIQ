import sys
from pathlib import Path

import streamlit as st
import sqlite3
import hashlib
import secrets
import json
import re
import shutil
import subprocess
import tempfile
from datetime import date, datetime


st.set_page_config(
    page_title="TenderIQ",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# USER AUTHENTICATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTH_DB = PROJECT_ROOT / "data" / "users.db"


def init_auth_db():
    """Create the users table if it does not already exist."""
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
        return True, "Account created successfully."

    except sqlite3.IntegrityError:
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
        return {
            "id": user_id,
            "name": name,
            "email": email
        }

    return None


def show_authentication_page():
    """Display login and signup UI."""

    st.markdown(
        """
        <style>

        /* =====================================================
           AUTHENTICATION PAGE
        ===================================================== */

        .main .block-container,
        div[data-testid="stMainBlockContainer"] {
            width: 430px !important;
            max-width: 430px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            padding-top: 55px !important;
            padding-bottom: 40px !important;
        }

        /* TenderIQ logo/header */
        .auth-header {
            text-align: center;
            margin-bottom: 25px;
        }

        .auth-header-icon {
            font-size: 38px;
            margin-bottom: 5px;
        }

        .auth-header-title {
            font-size: 30px;
            font-weight: 750;
            color: #17233c;
            margin: 0;
        }

        .auth-header-subtitle {
            font-size: 12px;
            color: #8490a6;
            margin-top: 6px;
        }

        /* Login / Signup card */
        div[data-testid="stTabs"] {
            width: 430px !important;
            max-width: 430px !important;
            box-sizing: border-box !important;

            margin-left: auto !important;
            margin-right: auto !important;

            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            padding: 8px 28px 28px 28px;

            box-shadow: 0 8px 30px rgba(40, 50, 80, 0.08);
        }

        /* Tab labels */
        div[data-testid="stTabs"] button[role="tab"] {
            color: #65728a !important;
            font-size: 13px !important;
            font-weight: 600 !important;
        }

        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #65558f !important;
        }

        /* Form labels */
        div[data-testid="stTabs"] label {
            color: #39445c !important;
            font-size: 12px !important;
            font-weight: 600 !important;
        }

        /* Input boxes */
        div[data-testid="stTabs"] input {
            border-radius: 8px !important;
            border: 1px solid #dfe3eb !important;
            background: #fafbfe !important;
        }

        div[data-testid="stTabs"] input:focus {
            border-color: #b9addc !important;
            box-shadow: 0 0 0 1px #b9addc !important;
        }

        /* Primary Login / Create Account button */
        div[data-testid="stTabs"] button[kind="primary"] {
            background: #e9e3f7 !important;
            color: #554879 !important;
            border: 1px solid #d8cfee !important;
            border-radius: 9px !important;
            font-weight: 650 !important;
            min-height: 40px !important;
        }

        div[data-testid="stTabs"] button[kind="primary"]:hover {
            background: #ded5f1 !important;
            border-color: #cbbfe4 !important;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='auth-header'>"
        "<div class='auth-header-icon'>📄</div>"
        "<div class='auth-header-title'>TenderIQ</div>"
        "<div class='auth-header-subtitle'>"
        "Tender Intelligence Assistant"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


    login_tab, signup_tab = st.tabs(
        ["🔐 Login", "📝 Create Account"]
    )

    with login_tab:

        st.subheader("Welcome back")

        login_email = st.text_input(
            "Email",
            placeholder="Enter your email",
            key="login_email"
        )

        login_password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            key="login_password"
        )

        if st.button(
            "Login",
            type="primary",
            use_container_width=True,
            key="login_button"
        ):

            if not login_email or not login_password:
                st.error("Please enter both email and password.")

            else:
                user = authenticate_user(
                    login_email,
                    login_password
                )

                if user:
                    st.session_state.authenticated = True
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Invalid email or password.")

    with signup_tab:

        st.subheader("Create your account")

        signup_name = st.text_input(
            "Name",
            placeholder="Enter your name",
            key="signup_name"
        )

        signup_email = st.text_input(
            "Email",
            placeholder="Enter your email",
            key="signup_email"
        )

        signup_password = st.text_input(
            "Password",
            type="password",
            placeholder="Create a password",
            key="signup_password"
        )

        signup_confirm = st.text_input(
            "Confirm Password",
            type="password",
            placeholder="Re-enter your password",
            key="signup_confirm"
        )

        if st.button(
            "Create Account",
            type="primary",
            use_container_width=True,
            key="signup_button"
        ):

            if not signup_name or not signup_email or not signup_password:
                st.error("Please fill all fields.")

            elif "@" not in signup_email:
                st.error("Please enter a valid email address.")

            elif len(signup_password) < 6:
                st.error("Password must contain at least 6 characters.")

            elif signup_password != signup_confirm:
                st.error("Passwords do not match.")

            else:
                success, message = create_user(
                    signup_name,
                    signup_email,
                    signup_password
                )

                if success:
                    st.success(message)
                    st.info("You can now login using your email and password.")
                else:
                    st.error(message)


init_auth_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "user" not in st.session_state:
    st.session_state.user = None


if not st.session_state.authenticated:
    show_authentication_page()
    st.stop()


# ============================================================
# NOTIFICATION SYSTEM
# ============================================================

NOTIFICATION_REMINDER_DAYS = [7, 3, 1, 0]


def init_notification_db():
    """Create tender and notification tables in the same SQLite DB."""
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
    """
    Check tender closing dates and create due notifications.
    Duplicate notifications are prevented by the database.
    """
    from datetime import date, datetime

    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT tender_id, name, closing_date
        FROM tenders
        WHERE closing_date IS NOT NULL
          AND closing_date != ''
    """)

    tenders = cursor.fetchall()

    today = date.today()

    for tender_id, tender_name, closing_date in tenders:

        try:
            closing = datetime.strptime(
                closing_date,
                "%Y-%m-%d"
            ).date()
        except ValueError:
            continue

        days_left = (closing - today).days
        notification_type = get_notification_type(days_left)

        if notification_type is None:
            continue

        if days_left == 0:
            message = (
                f"🚨 {tender_id} — {tender_name} "
                f"closes TODAY."
            )
        elif days_left == 1:
            message = (
                f"⚠️ {tender_id} — {tender_name} "
                f"closes TOMORROW."
            )
        else:
            message = (
                f"⚠️ {tender_id} — {tender_name} "
                f"closes in {days_left} days."
            )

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


init_notification_db()


# ============================================================
# PROJECT PATH
# ============================================================

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# BACKEND
# ============================================================

from src.generation.rag import answer_question


# ============================================================
# PAGE CONFIG
# ============================================================



# ============================================================
# TENDER DATA
# ============================================================
#
# closing_date is intentionally NOT hardcoded here.
# It is read automatically from chunks.json below.
#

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


# ============================================================
# AUTOMATIC BID CLOSING DATE SYNC
# ============================================================

# The application looks for chunks.json in the common project locations.
# If it is stored somewhere else, the recursive fallback finds it automatically.
CHUNKS_JSON_CANDIDATES = [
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
        print("[TenderIQ] chunks.json not found. Closing dates were not updated.")
        return {}

    try:
        bid_end_dates = extract_bid_end_dates_from_chunks(chunks_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[TenderIQ] Could not read chunks.json: {exc}")
        return {}

    if not bid_end_dates:
        print(f"[TenderIQ] No Bid End Date/Time values found in {chunks_path}")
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

    print(f"[TenderIQ] Source: {chunks_path}")
    for bid_number, closing_date in updated.items():
        print(f"[TenderIQ] {bid_number} -> closing_date={closing_date}")

    return updated


def load_tenders_from_database():
    """Load all tender records from users.db for the live selector."""
    conn = sqlite3.connect(AUTH_DB)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT tender_id, name, ministry, closing_date, pdf_path
        FROM tenders
        ORDER BY id ASC
    """)

    rows = cursor.fetchall()
    conn.close()

    tenders = {}
    for tender_id, name, ministry, closing_date, pdf_path in rows:
        tenders[tender_id] = {
            "name": name or f"Tender {tender_id}",
            "ministry": ministry or "Not specified",
            "closing_date": closing_date,
            "pdf_path": pdf_path,
        }

    return tenders


# 1. Make sure all configured tenders exist in users.db.
sync_tenders_to_database()

# 2. Read Bid End Date/Time from chunks.json and update users.db.
# reminder.py then reads these database dates when it runs.
update_closing_dates_from_chunks()

# The four original tenders are seeded above. From this point onward,
# the selector also includes tenders added through the upload pipeline.
TENDERS = load_tenders_from_database()


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_tender" not in st.session_state:
    st.session_state.selected_tender = next(iter(TENDERS), None)

if "uploaded_pdfs" not in st.session_state:
    st.session_state.uploaded_pdfs = []


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def tender_display(tender_id):
    """
    Returns the complete tender display text.
    """
    return f"{tender_id} — {TENDERS[tender_id]['name']}"


def change_tender(tender_id):
    """
    Changes the selected tender and clears the previous chat.
    """
    if tender_id != st.session_state.selected_tender:

        st.session_state.messages = []

        st.session_state.selected_tender = tender_id


def ask_tender_question(question, spinner_text="Analyzing tender document..."):
    """
    Sends the question to the RAG backend.
    """

    selected_tender = st.session_state.selected_tender

    full_question = f"{question} for {selected_tender}"

    with st.spinner(spinner_text):

        try:

            result = answer_question(full_question)

            answer = result.get(
                "answer",
                "I couldn't find an answer in the tender document.",
            )

            if not answer:
                answer = (
                    "I couldn't find an answer in the "
                    "selected tender document."
                )

        except Exception as e:

            answer = (
                "Sorry, I couldn't process your question "
                "right now. Please try again."
            )

    return answer


# ============================================================
# INCREMENTAL TENDER INGESTION
# ============================================================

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
        raise RuntimeError(
            f"{stage_name} failed.\n\n{detail[-6000:]}"
        )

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
    """Build database records from the newly generated chunks."""
    records = {}
    fallback_ministry = {}

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        bid = str(chunk.get("bid_number") or "").strip()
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
        # Keep the embedding model in memory; it is unchanged.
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

        # 9. Commit production artifacts only now.
        backup_dir = commit_incremental_artifacts(incremental_dir)

        # 10. Update the existing tender database from the new chunks.
        records = extract_tender_records_from_chunks(read_chunks_file(chunks_file))
        if not records:
            raise RuntimeError(
                "The PDF was indexed, but no GeM BID number was found in the "
                "generated chunks. Production artifacts were already committed; "
                "please inspect the staged run before retrying."
            )

        for record in records:
            record["pdf_path"] = str(pdf_path)

        save_tender_records(records)
        refresh_retriever_cache()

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
        raise


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ========================================================
       GLOBAL
    ======================================================== */

    .stApp {
        background: #f6f8fc;
    }

    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 7rem;
        max-width: 1400px;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }


    /* ========================================================
       SIDEBAR
    ======================================================== */

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Streamlit can add a top spacer around the sidebar content.
       Collapse that spacer so Notifications starts at the top. */
    section[data-testid="stSidebar"] .stMainBlockContainer,
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* ========================================================
       FIXED USER ACCOUNT AT BOTTOM OF SIDEBAR
    ======================================================== */

    section[data-testid="stSidebar"] > div {
        padding-bottom: 145px !important;
    }

    .st-key-sidebar_account {
        position: fixed !important;
        left: 0 !important;
        bottom: 0 !important;
        width: 320px !important;
        max-width: 100vw !important;
        box-sizing: border-box !important;
        padding: 9px 16px 10px 16px !important;
        background: rgba(255, 255, 255, 0.98) !important;
        border-top: 1px solid #e5e7eb !important;
        z-index: 999999 !important;
    }

    .sidebar-user-card {
        padding: 8px 10px;
        background: #f6f8fc;
        border: 1px solid #e5e7eb;
        border-radius: 9px;
        margin-bottom: 7px;
    }

    .sidebar-user-name {
        font-size: 13px;
        font-weight: 650;
        color: #17233c;
        line-height: 1.25;
    }

    .sidebar-user-email {
        font-size: 10px;
        color: #8490a6;
        margin-top: 3px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    .sidebar-user-bottom button {
        min-height: 34px !important;
        margin: 0 !important;
    }

    @media (max-width: 700px) {
        .st-key-sidebar_account {
            width: 100vw !important;
            min-width: 0 !important;
        }
    }


    /* ========================================================
       BRAND
    ======================================================== */

    .brand-container {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 2px 22px 2px;
    }

    .brand-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: #f0eafa;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        flex-shrink: 0;
    }

    .brand-title {
        font-size: 19px;
        font-weight: 750;
        color: #17233c;
        line-height: 1.1;
    }

    .brand-subtitle {
        font-size: 11px;
        color: #8490a6;
        margin-top: 5px;
    }

    .sidebar-divider {
        height: 1px;
        background: #e1e4e9;
        margin: 0 0 24px 0;
    }


    /* ========================================================
       SIDEBAR SECTION TITLE
    ======================================================== */

    .sidebar-section-title {
        font-size: 15px;
        font-weight: 650;
        color: #17233c;
        margin: 0 0 10px 0;
    }


    /* ========================================================
       SIDEBAR BUTTONS
    ======================================================== */

    section[data-testid="stSidebar"] button {
        border-radius: 8px !important;
        border: 1px solid #d8dce4 !important;
        background: #ffffff !important;
        color: #24314b !important;
        font-size: 13px !important;
        min-height: 36px !important;
    }

    section[data-testid="stSidebar"] button:hover {
        border-color: #9ca7bb !important;
        background: #f8f9fc !important;
    }


    /* ========================================================
       CUSTOM TENDER SELECTOR
    ======================================================== */

    div[data-testid="stPopover"] {
        width: 100% !important;
    }

    div[data-testid="stPopover"] > button {
        width: 100% !important;
        min-height: 44px !important;

        border-radius: 9px !important;
        border: 1px solid #d8dce4 !important;

        background: #ffffff !important;
        color: #24314b !important;

        text-align: left !important;

        padding: 8px 12px !important;

        box-shadow: none !important;
    }

    div[data-testid="stPopover"] > button:hover {
        border-color: #9ca7bb !important;
        background: #f8f9fc !important;
    }

    div[data-testid="stPopover"] > button p {
        font-size: 12px !important;
        font-weight: 500 !important;

        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;

        margin: 0 !important;
    }


    /* ========================================================
       OPENED TENDER POPUP
    ======================================================== */

    div[data-testid="stPopoverBody"] {
        width: 760px !important;
        min-width: 760px !important;
        max-width: 760px !important;

        padding: 14px !important;
    }

    .stPopoverBody {
        width: 760px !important;
        min-width: 760px !important;
        max-width: 760px !important;

        padding: 14px !important;
    }


    /* ========================================================
       POPUP HEADER
    ======================================================== */

    .tender-popup-title {
        font-size: 12px;
        font-weight: 750;
        color: #65728a;
        letter-spacing: 0.3px;

        margin-bottom: 10px;
    }


    /* ========================================================
       TENDER OPTION BUTTONS
    ======================================================== */

    div[data-testid="stPopoverBody"] button {
        width: 100% !important;

        min-height: 46px !important;

        margin: 5px 0 !important;

        padding: 9px 13px !important;

        border-radius: 8px !important;

        border: 1px solid #e1e5ec !important;

        background: #ffffff !important;

        color: #24314b !important;

        text-align: left !important;

        box-shadow: none !important;
    }

    .stPopoverBody button {
        width: 100% !important;

        min-height: 46px !important;

        margin: 5px 0 !important;

        padding: 9px 13px !important;

        border-radius: 8px !important;

        border: 1px solid #e1e5ec !important;

        background: #ffffff !important;

        color: #24314b !important;

        text-align: left !important;

        box-shadow: none !important;
    }

    div[data-testid="stPopoverBody"] button:hover,
    .stPopoverBody button:hover {
        border-color: #aab3c2 !important;
        background: #f6f8fc !important;
    }

    div[data-testid="stPopoverBody"] button p,
    .stPopoverBody button p {
        margin: 0 !important;

        font-size: 13px !important;
        line-height: 1.35 !important;

        white-space: nowrap !important;
    }


    /* ========================================================
       LONG TENDER TEXT
    ======================================================== */

    div[data-testid="stPopoverBody"] button > div,
    .stPopoverBody button > div {
        overflow-x: auto !important;
        overflow-y: hidden !important;

        white-space: nowrap !important;

        scrollbar-width: thin;
    }

    div[data-testid="stPopoverBody"] button > div::-webkit-scrollbar,
    .stPopoverBody button > div::-webkit-scrollbar {
        height: 6px;
    }

    div[data-testid="stPopoverBody"] button > div::-webkit-scrollbar-track,
    .stPopoverBody button > div::-webkit-scrollbar-track {
        background: #f1f3f7;
    }

    div[data-testid="stPopoverBody"] button > div::-webkit-scrollbar-thumb,
    .stPopoverBody button > div::-webkit-scrollbar-thumb {
        background: #b4bac5;
        border-radius: 10px;
    }



    /* ========================================================
       QUICK QUESTIONS
    ======================================================== */

    .quick-title {
        font-size: 15px;
        font-weight: 650;

        color: #17233c;

        margin: 10px 0 10px 0;
    }

    section[data-testid="stSidebar"] .quick-button button {
        font-size: 12px !important;
        min-height: 35px !important;
    }


    /* ========================================================
       SIDEBAR FOOTER
    ======================================================== */

    .sidebar-footer {
        text-align: center;

        color: #a0a8b7;

        font-size: 10px;

        padding: 22px 0 8px 0;
    }


    /* ========================================================
       TOP BAR
    ======================================================== */

    .top-bar {
        width: 100%;

        display: flex;

        justify-content: flex-end;

        align-items: flex-start;

        padding: 4px 4px 0 4px;

        margin-bottom: 10px;
    }

    .app-heading {
        text-align: right;
    }

    .app-heading-title {
        font-size: 18px;

        font-weight: 750;

        color: #17233c;

        line-height: 1.2;
    }

    .app-heading-subtitle {
        font-size: 11px;

        color: #7c879b;

        margin-top: 5px;
    }


    /* ========================================================
       SELECTED TENDER MAIN HEADER
    ======================================================== */

    .selected-tender-header {
        text-align: center;

        padding: 42px 60px 28px 60px;
    }

    .selected-tender-icon {
        width: 44px;
        height: 44px;

        margin: 0 auto 13px auto;

        border-radius: 12px;

        background: #f0eafa;

        display: flex;

        align-items: center;

        justify-content: center;

        font-size: 23px;
    }

    .selected-tender-bid {
        font-size: 14px;

        font-weight: 750;

        color: #65728a;

        margin-bottom: 8px;

        letter-spacing: 0.2px;
    }

    .selected-tender-name {
        font-size: 25px;

        font-weight: 760;

        color: #101b32;

        line-height: 1.3;

        max-width: 850px;

        margin: 0 auto;
    }

    .selected-tender-ministry {
        font-size: 11px;

        color: #8490a6;

        margin-top: 10px;
    }


    /* ========================================================
       ONLINE PILL
    ======================================================== */

    .online-pill-container {
        text-align: center;

        margin-top: 14px;

        margin-bottom: 30px;
    }

    .online-pill {
        display: inline-flex;

        align-items: center;

        gap: 7px;

        background: #e9fbf3;

        color: #079b67;

        border-radius: 18px;

        padding: 7px 14px;

        font-size: 10px;

        font-weight: 650;
    }

    .online-dot {
        width: 6px;
        height: 6px;

        border-radius: 50%;

        background: #16c784;
    }


    /* ========================================================
       CHAT AREA
    ======================================================== */

    div[data-testid="stChatMessage"] {
        padding-top: 4px;

        padding-bottom: 4px;
    }

    div[data-testid="stChatMessageContent"] {
        font-size: 14px;

        color: #26334c;
    }


    /* ========================================================
       USER MESSAGE
    ======================================================== */

    div[data-testid="stChatMessage"]:has(
        div[data-testid="chatAvatarIcon-user"]
    ) {
        background: #f8f9fc;

        border-radius: 14px;

        padding: 14px 16px;

        margin: 7px 0;
    }


    /* ========================================================
       ASSISTANT MESSAGE
    ======================================================== */

    div[data-testid="stChatMessage"]:has(
        div[data-testid="chatAvatarIcon-assistant"]
    ) {
        padding: 8px 16px;

        margin: 4px 0 12px 0;
    }


    /* ========================================================
       CHAT INPUT
    ======================================================== */

    div[data-testid="stChatInput"] {
        border-radius: 12px;
    }

    div[data-testid="stChatInput"] textarea {
        font-size: 13px !important;
    }


    /* ========================================================
       GENERAL SCROLLBAR
    ======================================================== */

    ::-webkit-scrollbar {
        width: 7px;

        height: 7px;
    }

    ::-webkit-scrollbar-track {
        background: transparent;
    }

    ::-webkit-scrollbar-thumb {
        background: #d5d9e2;

        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # ========================================================
    # NOTIFICATIONS
    # ========================================================

    notification_rows = check_and_create_notifications(
        st.session_state.user["id"]
    )

    unread_count = sum(
        1 for row in notification_rows
        if row[5] == 0
    )

    notification_title = (
        f"🔔 Notifications ({unread_count})"
        if unread_count
        else "🔔 Notifications"
    )

    st.html(
        f"""
        <div class="sidebar-section-title">
            {notification_title}
        </div>
        """
    )

    if notification_rows:

        for row in notification_rows[:5]:

            notification_id = row[0]
            message = row[3]
            is_read = row[5]

            if is_read == 0:
                st.warning(message)
            else:
                st.caption(f"✓ {message}")

        if unread_count > 0:

            if st.button(
                "✓ Mark all as read",
                use_container_width=True,
                key="mark_notifications_read"
            ):

                mark_all_notifications_read(
                    st.session_state.user["id"]
                )

                st.rerun()

    else:

        st.caption("No upcoming tender reminders.")

    st.html(
        '<div class="sidebar-divider" style="margin-top:24px;"></div>'
    )


    # ========================================================
    # BRAND
    # ========================================================

    st.html(
        """
        <div class="brand-container">

            <div class="brand-icon">
                📄
            </div>

            <div>

                <div class="brand-title">
                    TenderIQ
                </div>

                <div class="brand-subtitle">
                    Tender Intelligence Assistant
                </div>

            </div>

        </div>
        """
    )


    st.html(
        '<div class="sidebar-divider"></div>'
    )


    # ========================================================
    # NEW CHAT
    # ========================================================

    if st.button(
        "＋ New Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


    # ========================================================
    # ADD NEW TENDER PDF
    # ========================================================

    st.html(
        """
        <div class="sidebar-section-title">
            📄 Add New Tender
        </div>
        """
    )

    uploaded_pdf = st.file_uploader(
        "Upload a tender PDF",
        type=["pdf"],
        key="new_tender_pdf",
        help="Upload an additional tender PDF to the project."
    )

    if uploaded_pdf is not None:

        st.caption(f"Selected: {uploaded_pdf.name}")

        if st.button(
            "➕ Add PDF",
            use_container_width=True,
            key="add_pdf_button"
        ):

            upload_dir = PROJECT_ROOT / "data" / "raw"
            upload_dir.mkdir(parents=True, exist_ok=True)

            pdf_path = upload_dir / uploaded_pdf.name

            already_uploaded = any(
                item["name"] == uploaded_pdf.name
                for item in st.session_state.uploaded_pdfs
            )

            if pdf_path.exists() or already_uploaded:
                st.warning(
                    f"'{uploaded_pdf.name}' already exists in the upload folder. "
                    "Please use a different filename."
                )
            else:
                try:
                    with open(pdf_path, "wb") as f:
                        f.write(uploaded_pdf.getbuffer())

                    with st.status(
                        "Processing new tender...",
                        expanded=True
                    ) as status:
                        st.write("1/7  Running layout detection...")
                        st.write("2/7  Detecting tender sections...")
                        st.write("3/7  Extracting entities...")
                        st.write("4/7  Building metadata...")
                        st.write("5/7  Creating new chunks...")
                        st.write("6/7  Generating new embeddings...")
                        st.write("7/7  Updating FAISS incrementally...")

                        result = process_uploaded_tender(pdf_path)
                        status.update(
                            label="Tender indexed successfully",
                            state="complete",
                            expanded=False,
                        )

                    st.session_state.uploaded_pdfs.append(
                        {
                            "name": uploaded_pdf.name,
                            "path": str(pdf_path),
                        }
                    )

                    # Refresh the in-memory tender registry immediately.
                    TENDERS = load_tenders_from_database()

                    if result["records"]:
                        first_bid = result["records"][0]["tender_id"]
                        if first_bid in TENDERS:
                            st.session_state.selected_tender = first_bid

                    st.success(
                        f"Tender added successfully: {result['new_chunks']} new "
                        f"chunks indexed. FAISS now contains "
                        f"{result['final_vectors']} vectors."
                    )
                    st.rerun()

                except Exception as exc:
                    st.error("Tender processing failed. The existing production index was not intentionally rebuilt.")
                    st.exception(exc)


    st.html(
        '<div class="sidebar-divider" style="margin-top:24px;"></div>'
    )


    # ========================================================
    # SELECT TENDER TITLE
    # ========================================================

    st.html(
        """
        <div class="sidebar-section-title">
            🎯 Select Tender
        </div>
        """
    )


    # ========================================================
    # TENDER SELECTOR
    # ========================================================

    tender_options = list(TENDERS.keys())

    if not tender_options:
        st.error("No tenders are available. Please add a tender PDF.")
        st.stop()

    if st.session_state.selected_tender not in tender_options:
        st.session_state.selected_tender = tender_options[0]

    selected = st.session_state.selected_tender


    # --------------------------------------------------------
    # CUSTOM POPOVER
    # --------------------------------------------------------

    with st.popover(
        tender_display(selected),
        width="stretch",
    ):

        st.markdown(
            """
            <div class="tender-popup-title">
                SELECT A TENDER
            </div>
            """,
            unsafe_allow_html=True,
        )


        for tender_id in tender_options:

            button_label = tender_display(tender_id)

            if st.button(
                button_label,
                key=f"tender_option_{tender_id}",
                use_container_width=True,
            ):

                change_tender(tender_id)

                st.rerun()


    # ========================================================
    # CURRENT TENDER
    # ========================================================

    selected = st.session_state.selected_tender

    tender = TENDERS[selected]


    st.html(
        '<div class="sidebar-divider" style="margin-top:56px;"></div>'
    )


    # ========================================================
    # QUICK QUESTIONS
    # ========================================================

    st.html(
        """
        <div class="quick-title">
            ⚡ Quick Questions
        </div>
        """
    )


    quick_questions = [

        (
            "💰 EMD Amount",
            "What is the EMD amount?"
        ),

        (
            "🗓 Bid Closing Date",
            "What is the bid closing date?"
        ),

        (
            "📊 Minimum Turnover",
            "What is the minimum turnover?"
        ),

        (
            "📋 Documents Required",
            "What documents are required?"
        ),

        (
            "🎯 Eligibility",
            "What are the eligibility requirements?"
        ),

        (
            "🧾 Past Experience",
            "What is the past experience requirement?"
        ),

    ]


    # ========================================================
    # QUICK QUESTION BUTTONS
    # ========================================================

    for label, question in quick_questions:

        if st.button(
            label,
            key=f"quick_{label}",
            use_container_width=True,
        ):

            # Save user question
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question,
                }
            )


            # Generate answer
            answer = ask_tender_question(
                question,
                "Searching tender..."
            )


            # Save assistant response
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )


            st.rerun()


    st.html(
        '<div class="sidebar-divider" style="margin-top:24px;"></div>'
    )


    # ========================================================
    # UPLOADED PDFs
    # ========================================================

    if st.session_state.uploaded_pdfs:

        st.html(
            """
            <div class="quick-title">
                📚 Uploaded PDFs
            </div>
            """
        )

        for pdf in st.session_state.uploaded_pdfs:
            st.caption(f"• {pdf['name']}")


    # ========================================================
    # CLEAR CONVERSATION
    # ========================================================

    if st.button(
        "🗑 Clear Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


    # ========================================================
    # LOGGED-IN USER / ACCOUNT
    # ========================================================

    with st.container(key="sidebar_account"):
        st.html(
            f"""
            <div class="sidebar-user-card">
                <div class="sidebar-user-name">
                    👤 {st.session_state.user["name"]}
                </div>
                <div class="sidebar-user-email">
                    {st.session_state.user["email"]}
                </div>
            </div>
            """
        )

        if st.button(
            "🚪 Logout",
            use_container_width=True,
            key="logout_button"
        ):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.messages = []
            st.rerun()


    # ========================================================
    # FOOTER
    # ========================================================

    # Footer intentionally omitted from the visible sidebar.
    # The logged-in user/account section is fixed at the bottom.


# ============================================================
# MAIN TOP BAR
# ============================================================

st.html(
    """
    <div class="top-bar">

        <div class="app-heading">

            <div class="app-heading-title">
                Tender Intelligence Assistant
            </div>

            <div class="app-heading-subtitle">
                Ask questions and get answers directly from your
                tender documents
            </div>

        </div>

    </div>
    """
)


# ============================================================
# MAIN SELECTED TENDER HEADER
# ============================================================

selected_tender = st.session_state.selected_tender

selected_tender_data = TENDERS[selected_tender]


st.html(
    f"""
    <div class="selected-tender-header">

        <div class="selected-tender-icon">
            📄
        </div>

        <div class="selected-tender-bid">
            {selected_tender}
        </div>

        <div class="selected-tender-name">
            {selected_tender_data["name"]}
        </div>

        <div class="selected-tender-ministry">
            🏛 {selected_tender_data["ministry"]}
        </div>

    </div>


    <div class="online-pill-container">

        <div class="online-pill">

            <span class="online-dot"></span>

            AI Assistant Online

        </div>

    </div>
    """
)


# ============================================================
# NOTIFICATION SUMMARY
# ============================================================

unread_notifications = check_and_create_notifications(
    st.session_state.user["id"]
)

unread_notifications = [
    row for row in unread_notifications
    if row[5] == 0
]

if unread_notifications:

    st.info(
        f"🔔 You have {len(unread_notifications)} "
        f"tender reminder(s). Check the Notifications section "
        f"in the sidebar."
    )


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message(
            "user",
            avatar="🤖",
        ):

            st.write(
                message["content"]
            )


    else:

        with st.chat_message(
            "assistant",
            avatar="🤖",
        ):

            st.write(
                message["content"]
            )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask something about the selected tender..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if question:

    question = question.strip()


    if question:

        selected_tender = (
            st.session_state.selected_tender
        )


        # ====================================================
        # SAVE USER QUESTION
        # ====================================================

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )


        # ====================================================
        # ATTACH SELECTED TENDER
        # ====================================================

        full_question = (
            f"{question} for {selected_tender}"
        )


        # ====================================================
        # GENERATE ANSWER
        # ====================================================

        with st.spinner(
            "Analyzing tender document..."
        ):

            try:

                result = answer_question(
                    full_question
                )


                answer = result.get(
                    "answer",
                    "I couldn't find an answer in the tender document.",
                )


                if not answer:

                    answer = (
                        "I couldn't find an answer in the "
                        "selected tender document."
                    )


            except Exception as e:

                answer = (
                    "Sorry, I couldn't process your question "
                    "right now. Please try again."
                )


        # ====================================================
        # SAVE ASSISTANT RESPONSE
        # ====================================================

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )


        # ====================================================
        # REFRESH UI
        # ====================================================

        st.rerun()