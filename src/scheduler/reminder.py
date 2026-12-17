import os
import sqlite3
import smtplib
from pathlib import Path
from datetime import date, datetime
from email.message import EmailMessage

from dotenv import load_dotenv

from src.utils.logger import get_logger

logger = get_logger(__name__)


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
    5: "5_day",
    3: "3_day",
    2: "2_day",
    1: "1_day",
}


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    try:
        AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(AUTH_DB, timeout=30)
        conn.row_factory = sqlite3.Row
        logger.debug("Connected to reminder database: %s", AUTH_DB)
        return conn
    except Exception:
        logger.exception("Could not connect to reminder database: %s", AUTH_DB)
        raise


def ensure_tables():
    """Create/migrate the tables required by the reminder service."""
    logger.info("Checking reminder database tables.")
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

    # Extra e-mail recipients added by registered users.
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

    # Tracks reminder e-mails sent to those recipients, so each address
    # receives each reminder only once (even if several users added it).
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recipient_email_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL,
            tender_id TEXT NOT NULL,
            notification_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            email_sent INTEGER DEFAULT 0,
            email_error TEXT,
            UNIQUE(email, tender_id, notification_type)
        )
    """)

    conn.commit()
    conn.close()
    logger.info("Reminder database tables are ready.")


# ============================================================
# EMAIL
# ============================================================

def send_email(recipient_email, tender_id, tender_name, closing_date, days_remaining):
    """Send one reminder email and return (success, error)."""

    if not SMTP_EMAIL:
        logger.error("Email reminder cannot be sent: TENDERIQ_SMTP_EMAIL is not configured.")
        return False, "TENDERIQ_SMTP_EMAIL is not configured."

    if not SMTP_PASSWORD:
        logger.error("Email reminder cannot be sent: TENDERIQ_SMTP_PASSWORD is not configured.")
        return False, "TENDERIQ_SMTP_PASSWORD is not configured."

    if not recipient_email:
        logger.warning("Email reminder skipped because recipient email is empty.")
        return False, "Recipient email is empty."

    if not SMTP_HOST:
        logger.error("Email reminder cannot be sent: TENDERIQ_SMTP_HOST is not configured.")
        return False, "TENDERIQ_SMTP_HOST is not configured."

    if days_remaining == 1:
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

        logger.info("Reminder email accepted by SMTP for tender %s.", tender_id)
        return True, None

    except smtplib.SMTPAuthenticationError as exc:
        logger.exception("SMTP authentication failed for tender %s.", tender_id)
        return False, (
            f"SMTP authentication failed ({exc.smtp_code}): {exc.smtp_error!r}. "
            "For Gmail, use a Google App Password, not the normal account password."
        )
    except Exception as exc:
        logger.exception("Failed to send reminder email for tender %s.", tender_id)
        return False, f"{type(exc).__name__}: {exc}"


# ============================================================
# REMINDER LOGIC
# ============================================================

def build_message(tender_id, tender_name, days_remaining):
    if days_remaining == 1:
        return f"⚠️ {tender_id} — {tender_name} closes TOMORROW."
    return f"⚠️ {tender_id} — {tender_name} closes in {days_remaining} days."


def process_reminders():
    """Create due notifications and email every registered user."""
    today = date.today()
    logger.info("Reminder processing started. Date=%s Database=%s", today, AUTH_DB)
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

    logger.info(
        "Reminder candidates loaded: users=%d, tenders_with_closing_dates=%d",
        len(users), len(tenders)
    )
    print(f"Users found: {len(users)}")
    print(f"Tenders with closing dates: {len(tenders)}")

    new_reminders = 0
    emails_sent = 0
    email_failures = 0
    recipient_emails_sent = 0
    recipient_email_failures = 0

    for user in users:
        for tender in tenders:
            tender_id = tender["tender_id"]
            tender_name = tender["name"]
            closing_date = tender["closing_date"]

            try:
                closing = date.fromisoformat(str(closing_date).strip())
            except (TypeError, ValueError):
                logger.warning(
                    "Skipping tender %s due to invalid closing date: %r",
                    tender_id, closing_date
                )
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
            logger.info(
                "Attempting %s reminder for user_id=%s, tender_id=%s, closing_date=%s",
                notification_type, user["id"], tender_id, closing_date
            )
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
                logger.info(
                    "Reminder email sent successfully: user_id=%s tender_id=%s type=%s",
                    user["id"], tender_id, notification_type
                )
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
                logger.error(
                    "Reminder email failed: user_id=%s tender_id=%s type=%s error=%s",
                    user["id"], tender_id, notification_type, error
                )
                print(f"  FAILED: {error}")

    # --------------------------------------------------------
    # Extra recipients added by registered users.
    # Registered users already receive their own reminder above,
    # so their addresses are skipped here to avoid duplicates.
    # --------------------------------------------------------
    registered_emails = {user["email"].strip().lower() for user in users}
    recipient_rows = cursor.execute("""
        SELECT DISTINCT LOWER(TRIM(email)) AS email
        FROM notification_recipients
        WHERE email IS NOT NULL
          AND TRIM(email) != ''
    """).fetchall()
    extra_recipients = sorted(
        {row["email"] for row in recipient_rows} - registered_emails
    )

    logger.info("Extra reminder recipients loaded: %d", len(extra_recipients))
    print(f"Extra recipients found: {len(extra_recipients)}")

    for recipient in extra_recipients:
        for tender in tenders:
            tender_id = tender["tender_id"]
            tender_name = tender["name"]
            closing_date = tender["closing_date"]

            try:
                closing = date.fromisoformat(str(closing_date).strip())
            except (TypeError, ValueError):
                continue

            days_remaining = (closing - today).days
            if days_remaining not in REMINDER_DAYS:
                continue

            notification_type = REMINDER_DAYS[days_remaining]

            cursor.execute("""
                INSERT OR IGNORE INTO recipient_email_log (
                    email, tender_id, notification_type,
                    created_at, email_sent, email_error
                )
                VALUES (?, ?, ?, ?, 0, NULL)
            """, (
                recipient, tender_id, notification_type,
                datetime.now().isoformat(timespec="seconds")
            ))
            conn.commit()

            log_row = cursor.execute("""
                SELECT id, email_sent
                FROM recipient_email_log
                WHERE email = ?
                  AND tender_id = ?
                  AND notification_type = ?
            """, (recipient, tender_id, notification_type)).fetchone()

            # Retry failed emails on the next scheduler run.
            if int(log_row["email_sent"] or 0) == 1:
                continue

            logger.info(
                "Attempting %s reminder for extra recipient, tender_id=%s, closing_date=%s",
                notification_type, tender_id, closing_date
            )
            print(
                f"Sending {notification_type} email -> {recipient} (extra recipient) | "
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
                    UPDATE recipient_email_log
                    SET email_sent = 1,
                        email_error = NULL
                    WHERE id = ?
                """, (log_row["id"],))
                conn.commit()
                recipient_emails_sent += 1
                print("  SUCCESS: email accepted by SMTP server")
            else:
                cursor.execute("""
                    UPDATE recipient_email_log
                    SET email_sent = 0,
                        email_error = ?
                    WHERE id = ?
                """, (error, log_row["id"]))
                conn.commit()
                recipient_email_failures += 1
                logger.error(
                    "Reminder email failed for extra recipient: tender_id=%s type=%s error=%s",
                    tender_id, notification_type, error
                )
                print(f"  FAILED: {error}")

    conn.close()

    logger.info(
        "Reminder processing finished: users=%d tenders=%d new_reminders=%d emails_sent=%d email_failures=%d",
        len(users), len(tenders), new_reminders, emails_sent, email_failures
    )
    print("\n" + "=" * 60)
    print(f"Users checked : {len(users)}")
    print(f"Tenders checked: {len(tenders)}")
    print(f"New reminders : {new_reminders}")
    print(f"Emails sent   : {emails_sent}")
    print(f"Email failures: {email_failures}")
    print(f"Extra recipients checked : {len(extra_recipients)}")
    print(f"Extra recipient emails sent: {recipient_emails_sent}")
    print(f"Extra recipient email failures: {recipient_email_failures}")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    logger.info("TenderIQ Reminder Scheduler starting.")
    print("=" * 60)
    print("TenderIQ Reminder Scheduler")
    print("=" * 60)

    try:
        ensure_tables()
        process_reminders()
    except Exception:
        logger.exception("Reminder scheduler terminated with an unexpected error.")
        raise
