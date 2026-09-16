import os
import sqlite3
import smtplib
from pathlib import Path
from datetime import date, datetime
from email.message import EmailMessage

from dotenv import load_dotenv


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTH_DB = PROJECT_ROOT / "data" / "users.db"

# Always load the project-root .env file.
load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# EMAIL SETTINGS
# ============================================================

SMTP_HOST = os.getenv("TENDERIQ_SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("TENDERIQ_SMTP_PORT", "587"))
SMTP_EMAIL = os.getenv("TENDERIQ_SMTP_EMAIL", "").strip()
SMTP_PASSWORD = os.getenv("TENDERIQ_SMTP_PASSWORD", "").strip()
SMTP_USE_TLS = os.getenv("TENDERIQ_SMTP_USE_TLS", "true").strip().lower() == "true"


# ============================================================
# REMINDER SETTINGS
# ============================================================

REMINDER_DAYS = {
    7: "7_day",
    3: "3_day",
    1: "1_day",
    0: "0_day",
}


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(AUTH_DB, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_tables():
    """Create/migrate the tables required by the reminder service."""
    conn = get_connection()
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

    columns = {
        row["name"]
        for row in cursor.execute("PRAGMA table_info(notifications)").fetchall()
    }

    if "email_sent" not in columns:
        cursor.execute("""
            ALTER TABLE notifications
            ADD COLUMN email_sent INTEGER DEFAULT 0
        """)

    if "email_error" not in columns:
        cursor.execute("""
            ALTER TABLE notifications
            ADD COLUMN email_error TEXT
        """)

    conn.commit()
    conn.close()


# ============================================================
# EMAIL
# ============================================================

def send_email(recipient_email, tender_id, tender_name, closing_date, days_remaining):
    """Send one reminder email and return (success, error)."""

    if not SMTP_EMAIL:
        return False, "TENDERIQ_SMTP_EMAIL is not configured."

    if not SMTP_PASSWORD:
        return False, "TENDERIQ_SMTP_PASSWORD is not configured."

    if not recipient_email:
        return False, "Recipient email is empty."

    if not SMTP_HOST:
        return False, "TENDERIQ_SMTP_HOST is not configured."

    if days_remaining == 0:
        timing_text = "closes TODAY"
    elif days_remaining == 1:
        timing_text = "closes TOMORROW"
    else:
        timing_text = f"closes in {days_remaining} days"

    msg = EmailMessage()
    msg["Subject"] = f"TenderIQ Reminder: {tender_id} — {timing_text}"
    msg["From"] = SMTP_EMAIL
    msg["To"] = recipient_email
    msg.set_content(
        f"""TenderIQ Tender Reminder

Tender ID: {tender_id}
Tender: {tender_name}
Closing Date: {closing_date}
Status: This tender {timing_text}.

Please review the tender and complete your bid submission before the closing date.

Regards,
TenderIQ
Tender Intelligence Assistant
"""
    )

    try:
        if SMTP_USE_TLS:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(SMTP_EMAIL, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
                server.ehlo()
                server.login(SMTP_EMAIL, SMTP_PASSWORD)
                server.send_message(msg)

        return True, None

    except smtplib.SMTPAuthenticationError as exc:
        return False, (
            f"SMTP authentication failed ({exc.smtp_code}): {exc.smtp_error!r}. "
            "For Gmail, use a Google App Password, not the normal account password."
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


# ============================================================
# REMINDER LOGIC
# ============================================================

def build_message(tender_id, tender_name, days_remaining):
    if days_remaining == 0:
        return f"🚨 {tender_id} — {tender_name} closes TODAY."
    if days_remaining == 1:
        return f"⚠️ {tender_id} — {tender_name} closes TOMORROW."
    return f"⚠️ {tender_id} — {tender_name} closes in {days_remaining} days."


def process_reminders():
    """Create due notifications and email every registered user."""
    today = date.today()
    print(f"Date: {today}")
    print(f"Database: {AUTH_DB}")

    conn = get_connection()
    cursor = conn.cursor()

    users = cursor.execute("""
        SELECT id, name, email
        FROM users
        WHERE email IS NOT NULL
          AND TRIM(email) != ''
    """).fetchall()

    tenders = cursor.execute("""
        SELECT tender_id, name, ministry, closing_date
        FROM tenders
        WHERE closing_date IS NOT NULL
          AND TRIM(closing_date) != ''
    """).fetchall()

    print(f"Users found: {len(users)}")
    print(f"Tenders with closing dates: {len(tenders)}")

    new_reminders = 0
    emails_sent = 0
    email_failures = 0

    for user in users:
        for tender in tenders:
            tender_id = tender["tender_id"]
            tender_name = tender["name"]
            closing_date = tender["closing_date"]

            try:
                closing = date.fromisoformat(str(closing_date).strip())
            except (TypeError, ValueError):
                print(f"Skipping invalid closing date: {tender_id} -> {closing_date}")
                continue

            days_remaining = (closing - today).days
            if days_remaining not in REMINDER_DAYS:
                continue

            notification_type = REMINDER_DAYS[days_remaining]
            message = build_message(tender_id, tender_name, days_remaining)

            existing = cursor.execute("""
                SELECT id, email_sent, email_error
                FROM notifications
                WHERE user_id = ?
                  AND tender_id = ?
                  AND notification_type = ?
            """, (user["id"], tender_id, notification_type)).fetchone()

            if existing is None:
                cursor.execute("""
                    INSERT INTO notifications (
                        user_id, tender_id, notification_type,
                        message, created_at, is_read,
                        email_sent, email_error
                    )
                    VALUES (?, ?, ?, ?, ?, 0, 0, NULL)
                """, (
                    user["id"], tender_id, notification_type,
                    message, datetime.now().isoformat(timespec="seconds")
                ))
                conn.commit()
                new_reminders += 1

                existing = cursor.execute("""
                    SELECT id, email_sent, email_error
                    FROM notifications
                    WHERE user_id = ?
                      AND tender_id = ?
                      AND notification_type = ?
                """, (user["id"], tender_id, notification_type)).fetchone()

            # Retry failed emails on the next scheduler run.
            if int(existing["email_sent"] or 0) == 1:
                continue

            recipient = user["email"].strip()
            print(
                f"Sending {notification_type} email -> {recipient} | "
                f"{tender_id} | {closing_date}"
            )

            success, error = send_email(
                recipient_email=recipient,
                tender_id=tender_id,
                tender_name=tender_name,
                closing_date=closing_date,
                days_remaining=days_remaining,
            )

            if success:
                cursor.execute("""
                    UPDATE notifications
                    SET email_sent = 1,
                        email_error = NULL
                    WHERE id = ?
                """, (existing["id"],))
                conn.commit()
                emails_sent += 1
                print(f"  SUCCESS: email accepted by SMTP server")
            else:
                cursor.execute("""
                    UPDATE notifications
                    SET email_sent = 0,
                        email_error = ?
                    WHERE id = ?
                """, (error, existing["id"]))
                conn.commit()
                email_failures += 1
                print(f"  FAILED: {error}")

    conn.close()

    print("\n" + "=" * 60)
    print(f"Users checked : {len(users)}")
    print(f"Tenders checked: {len(tenders)}")
    print(f"New reminders : {new_reminders}")
    print(f"Emails sent   : {emails_sent}")
    print(f"Email failures: {email_failures}")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TenderIQ Reminder Scheduler")
    print("=" * 60)

    ensure_tables()
    process_reminders()
