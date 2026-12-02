
import sqlite3
import math
import hashlib
import hmac
import secrets
import re

from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "phishguard.db"

VALID_SCAN_TYPES = {"sms", "email", "url"}


# ==============================
# DATABASE CONNECTION
# ==============================

def get_connection():
    DATABASE_DIR.mkdir(exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# ==============================
# PASSWORD SECURITY
# ==============================

def hash_password(password):
    salt = secrets.token_bytes(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        600000
    )

    return salt.hex() + ":" + password_hash.hex()


def verify_password(password, stored_hash):
    try:
        salt_hex, original_hash = stored_hash.split(":")

        salt = bytes.fromhex(salt_hex)

        new_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            600000
        )

        return hmac.compare_digest(
            new_hash.hex(),
            original_hash
        )

    except (ValueError, TypeError):
        return False


# ==============================
# SCORE VALIDATION
# ==============================

def validate_score(value, field_name):
    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {field_name} value.")

    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"{field_name} must be between 0 and 100.")

    return value


# ==============================
# DATABASE INITIALIZATION
# ==============================

def init_db():

    with get_connection() as connection:

        # Existing scan history table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_type TEXT NOT NULL,
                result TEXT NOT NULL,
                confidence REAL,
                phishing_score REAL,
                legitimate_score REAL,
                created_at TEXT NOT NULL
            )
        """)

        # New users table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    print("PhishGuard database initialized successfully.")


# ==============================
# USER REGISTRATION
# ==============================

def create_user(name, email, password):

    name = str(name).strip()
    email = str(email).strip().lower()

    if not name or len(name) > 80:
        raise ValueError("Please enter a valid name.")

    if len(email) > 254 or not re.fullmatch(
        r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
        email
    ):
        raise ValueError("Please enter a valid email address.")

    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")

    if len(password) > 128:
        raise ValueError("Password is too long.")

    password_hash = hash_password(password)

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with get_connection() as connection:

            cursor = connection.execute("""
                INSERT INTO users (
                    name,
                    email,
                    password_hash,
                    created_at
                )
                VALUES (?, ?, ?, ?)
            """, (
                name,
                email,
                password_hash,
                created_at
            ))

            connection.commit()

            return cursor.lastrowid

    except sqlite3.IntegrityError:
        raise ValueError("An account with this email already exists.")


# ==============================
# USER LOGIN
# ==============================

def authenticate_user(email, password):

    email = str(email).strip().lower()

    with get_connection() as connection:

        user = connection.execute("""
            SELECT id, name, email, password_hash
            FROM users
            WHERE email = ?
        """, (email,)).fetchone()

    if user is None:
        return None

    if not verify_password(password, user["password_hash"]):
        return None

    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"]
    }


# ==============================
# EXISTING SCAN HISTORY SYSTEM
# ==============================

def save_scan(
    scan_type,
    result,
    confidence=None,
    phishing_score=None,
    legitimate_score=None
):

    if scan_type not in VALID_SCAN_TYPES:
        raise ValueError("Invalid scan type.")

    if not isinstance(result, str) or not result.strip():
        raise ValueError("Invalid scan result.")

    confidence = validate_score(confidence, "Confidence")
    phishing_score = validate_score(phishing_score, "Phishing score")
    legitimate_score = validate_score(legitimate_score, "Legitimate score")

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO scan_history (
                scan_type,
                result,
                confidence,
                phishing_score,
                legitimate_score,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            scan_type,
            result.strip(),
            confidence,
            phishing_score,
            legitimate_score,
            created_at
        ))

        connection.commit()


def get_recent_scans(limit=10):

    limit = max(1, min(int(limit), 100))

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM scan_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_all_scans(limit=100):

    limit = max(1, min(int(limit), 100))

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM scan_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_dashboard_stats():

    with get_connection() as connection:

        total = connection.execute("""
            SELECT COUNT(*) FROM scan_history
        """).fetchone()[0]

        sms = connection.execute("""
            SELECT COUNT(*) FROM scan_history
            WHERE scan_type = 'sms'
        """).fetchone()[0]

        email = connection.execute("""
            SELECT COUNT(*) FROM scan_history
            WHERE scan_type = 'email'
        """).fetchone()[0]

        url = connection.execute("""
            SELECT COUNT(*) FROM scan_history
            WHERE scan_type = 'url'
        """).fetchone()[0]

        flagged = connection.execute("""
            SELECT COUNT(*) FROM scan_history
            WHERE result IN (
                'SPAM',
                'PHISHING',
                'POTENTIALLY PHISHING'
            )
        """).fetchone()[0]

        legitimate = connection.execute("""
            SELECT COUNT(*) FROM scan_history
            WHERE result IN (
                'NOT SPAM',
                'LEGITIMATE',
                'NOT FLAGGED'
            )
        """).fetchone()[0]

    return {
        "total_scans": total,
        "sms_scans": sms,
        "email_scans": email,
        "url_scans": url,
        "flagged_scans": flagged,
        "legitimate_scans": legitimate
    }


def clear_history():

    with get_connection() as connection:

        connection.execute("DELETE FROM scan_history")
        connection.commit()
