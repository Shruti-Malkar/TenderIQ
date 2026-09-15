import os
import sqlite3
import smtplib
from pathlib import Path
from datetime import date
from email.message import EmailMessage

from dotenv import load_dotenv


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUTH_DB = PROJECT_ROOT / "data" / "users.db"

# Load .env from project root
load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# EMAIL SETTINGS
# ============================================================

SMTP_HOST = os.getenv("TENDERIQ_SMTP_HOST", "")
SMTP_PORT = int(os.getenv("TENDERIQ_SMTP_PORT", "587"))
SMTP_EMAIL = os.getenv("TENDERIQ_SMTP_EMAIL", "")
SMTP_PASSWORD = os.getenv("TENDERIQ_SMTP_PASSWORD", "")
SMTP_USE_TLS = os.getenv("TENDERIQ_SMTP_USE_TLS", "true").lower() == "true"


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    return conn


# ============================================================
# DATABASE MIGRATION
# ============================================================

def ensure_tables():
    conn = get_connection()
    cursor = conn.cursor()

    # Tenders table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tenders (
            tender_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            ministry TEXT,
            closing_date TEXT,
            pdf_path TEXT
        )
    """)

    # Notifications table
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

    # Add email_sent column if it doesn't exist
    columns = [
        row["name"]
        for row in cursor.execute(
            "PRAGMA table_info(notifications)"
        ).fetchall()
    ]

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

def send_email(
    recipient_email,
    tender_id,
    tender_name,
    closing_date,
    days_remaining
):
    """
    Send tender reminder email.
    Returns:
        (True, None) on success
        (False, error_message) on failure
    """

    if not SMTP_HOST:
        return False, "SMTP host is not configured."

    if not SMTP_EMAIL:
        return False, "SMTP sender email is not configured."

    if not SMTP_PASSWORD:
        return False, "SMTP password/app password is not configured."

    if not recipient_email:
        return False, "Recipient email is empty."

    try:
        msg = EmailMessage()

        msg["Subject"] = (
            f"Tender Reminder: {tender_name} closes in "
            f"{days_remaining} day(s)"
        )

        msg["From"] = SMTP_EMAIL
        msg["To"] = recipient_email

        if days_remaining == 0:
            timing_text = "closes TODAY"
        elif days_remaining == 1:
            timing_text = "closes TOMORROW"
        else:
            timing_text = f"closes in {days_remaining} days"

        msg.set_content(
            f"""TenderIQ Tender Reminder

Tender ID:
{tender_id}

Tender:
{tender_name}

Ministry:
See TenderIQ for details.

Closing Date:
{closing_date}

Status:
This tender {timing_text}.

Please review the tender and complete your bid submission before the closing date.

Regards,
TenderIQ
Tender Intelligence Assistant
"""
        )

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:

            if SMTP_USE_TLS:
                server.starttls()

            server.login(SMTP_EMAIL, SMTP_PASSWORD)

            server.send_message(msg)

        return True, None

    except Exception as e:
        return False, str(e)


# ============================================================
# REMINDER LOGIC
# ============================================================

def process_reminders():
    today = date.today()

    print(f"Date: {today}")

    conn = get_connection()
    cursor = conn.cursor()

    # --------------------------------------------------------
    # Get all users
    # --------------------------------------------------------

    users = cursor.execute("""
        SELECT id, name, email
        FROM users
        WHERE email IS NOT NULL
          AND email != ''
    """).fetchall()

    # --------------------------------------------------------
    # Get all tenders having a closing date
    # --------------------------------------------------------

    tenders = cursor.execute("""
        SELECT tender_id, name, ministry, closing_date
        FROM tenders
        WHERE closing_date IS NOT NULL
          AND closing_date != ''
    """).fetchall()

    users_checked = len(users)
    tenders_checked = len(tenders)

    new_reminders = 0
    emails_sent = 0
    email_failures = 0

    # Reminder milestones
    reminder_days = {
        7: "7_day",
        3: "3_day",
        1: "1_day",
        0: "0_day",
    }

    # --------------------------------------------------------
    # Process every user + tender
    # --------------------------------------------------------

    for user in users:

        user_id = user["id"]
        user_email = user["email"]

        for tender in tenders:

            tender_id = tender["tender_id"]
            tender_name = tender["name"]
            closing_date = tender["closing_date"]

            # ----------------------------------------------
            # Parse closing date
            # ----------------------------------------------

            try:
                closing = date.fromisoformat(closing_date)
            except ValueError:
                print(
                    f"Skipping invalid closing date: "
                    f"{tender_id} -> {closing_date}"
                )
                continue

            days_remaining = (closing - today).days

            # Only 7, 3, 1 and 0 day reminders
            if days_remaining not in reminder_days:
                continue

            notification_type = reminder_days[days_remaining]

            # ----------------------------------------------
            # Check existing notification
            # ----------------------------------------------

            existing = cursor.execute("""
                SELECT id, email_sent, email_error
                FROM notifications
                WHERE user_id = ?
                  AND tender_id = ?
                  AND notification_type = ?
            """, (
                user_id,
                tender_id,
                notification_type
            )).fetchone()

            # ----------------------------------------------
            # Create notification if it doesn't exist
            # ----------------------------------------------

            if existing is None:

                if days_remaining == 0:
                    message = (
                        f"⚠️ {tender_id} — {tender_name} "
                        f"closes today."
                    )

                elif days_remaining == 1:
                    message = (
                        f"⚠️ {tender_id} — {tender_name} "
                        f"closes tomorrow."
                    )

                else:
                    message = (
                        f"⚠️ {tender_id} — {tender_name} "
                        f"closes in {days_remaining} days."
                    )

                cursor.execute("""
                    INSERT INTO notifications (
                        user_id,
                        tender_id,
                        notification_type,
                        message,
                        created_at,
                        is_read,
                        email_sent,
                        email_error
                    )
                    VALUES (?, ?, ?, ?, datetime('now'), 0, 0, NULL)
                """, (
                    user_id,
                    tender_id,
                    notification_type,
                    message
                ))

                conn.commit()

                new_reminders += 1

                # Get inserted notification
                existing = cursor.execute("""
                    SELECT id, email_sent, email_error
                    FROM notifications
                    WHERE user_id = ?
                      AND tender_id = ?
                      AND notification_type = ?
                """, (
                    user_id,
                    tender_id,
                    notification_type
                )).fetchone()

            # ----------------------------------------------
            # IMPORTANT FIX:
            #
            # Even if notification already exists,
            # send email if email_sent = 0
            # ----------------------------------------------

            if existing["email_sent"] == 0:

                print(
                    f"Sending email to {user_email} "
                    f"for {tender_id} "
                    f"({days_remaining} days remaining)..."
                )

                success, error = send_email(
                    recipient_email=user_email,
                    tender_id=tender_id,
                    tender_name=tender_name,
                    closing_date=closing_date,
                    days_remaining=days_remaining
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

                    print(
                        f"  Email sent successfully to {user_email}"
                    )

                else:

                    cursor.execute("""
                        UPDATE notifications
                        SET email_error = ?
                        WHERE id = ?
                    """, (
                        error,
                        existing["id"]
                    ))

                    conn.commit()

                    email_failures += 1

                    print(
                        f"  Email failed: {error}"
                    )

    conn.close()

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print(f"Users checked: {users_checked}")
    print(f"Tenders checked: {tenders_checked}")
    print(f"New reminders: {new_reminders}")
    print(f"Emails sent: {emails_sent}")
    print(f"Email failures: {email_failures}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TenderIQ Reminder Scheduler")
    print("=" * 60)

    ensure_tables()

    process_reminders()

    print("=" * 60)