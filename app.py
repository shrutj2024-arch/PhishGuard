import os
import re
import string
import ipaddress
import secrets
import hmac
import logging
from functools import wraps
import joblib
import pandas as pd

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, abort
)
from pathlib import Path
from urllib.parse import urlparse

from database import (
    init_db,
    save_scan,
    get_recent_scans,
    get_all_scans,
    get_dashboard_stats,
    clear_history,
    create_user,
    authenticate_user
)


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

secret_key = os.environ.get("FLASK_SECRET_KEY")

if not secret_key:
    secret_key = secrets.token_hex(32)
    print("WARNING: Temporary development secret key generated.")

app.secret_key = secret_key
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024

app.logger.setLevel(logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

VALID_SCANNERS = ["sms", "email", "url"]

TEXT_MAX_LENGTH = 5000
URL_MAX_LENGTH = 2048


# ==========================================
# CSRF PROTECTION
# ==========================================

def generate_csrf_token():
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)

    return session["_csrf_token"]


app.jinja_env.globals["csrf_token"] = generate_csrf_token


def validate_csrf():
    submitted_token = request.form.get("csrf_token", "")
    session_token = session.get("_csrf_token", "")

    if (
        not submitted_token
        or not session_token
        or not hmac.compare_digest(
            submitted_token,
            session_token
        )
    ):
        abort(400, description="Invalid or missing security token.")


# ==========================================
# LOGIN REQUIRED DECORATOR
# ==========================================

def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


# ==========================================
# INITIALIZE DATABASE
# ==========================================

init_db()


# ==========================================
# LOAD EXISTING ML MODELS
# ==========================================

def load_model(filename):
    path = MODEL_DIR / filename

    if not path.exists():
        app.logger.error("Model file not found: %s", path)
        return None

    try:
        return joblib.load(path)
    except Exception:
        app.logger.exception("Could not load model: %s", filename)
        return None


spam_model = load_model("spam_model.pkl")
spam_vectorizer = load_model("tfidf_vectorizer.pkl")

email_model = load_model("phishing_model.pkl")
email_vectorizer = load_model("phishing_tfidf_vectorizer.pkl")

url_model = load_model("url_lexical_model.pkl")
url_features = load_model("url_lexical_features.pkl")


print("\n========== PHISHGUARD MODEL STATUS ==========")
print("SMS model:", spam_model is not None)
print("Email model:", email_model is not None)
print("URL model:", url_model is not None)
print("URL features:", len(url_features) if url_features is not None else 0)
print("==============================================\n")


# ==========================================
# URL FEATURE EXTRACTION
# ==========================================

def extract_url_features(raw_url):

    url = str(raw_url).strip()

    if not url:
        raise ValueError("Please enter a valid URL.")

    if len(url) > URL_MAX_LENGTH:
        raise ValueError("URL must not exceed 2048 characters.")

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    try:
        parsed = urlparse(url)

        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are accepted.")

        hostname = (parsed.hostname or "").lower()

        if not hostname:
            raise ValueError("Please enter a valid URL.")

        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URLs containing embedded credentials are not accepted.")

        # Accessing port also detects malformed port values.
        port = parsed.port

        if port is not None and not (1 <= port <= 65535):
            raise ValueError("Invalid URL port.")

    except ValueError as exc:
        raise ValueError(str(exc))

    except Exception:
        raise ValueError("Please enter a valid HTTP or HTTPS URL.")

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    parts = hostname.split(".")
    tld = parts[-1] if len(parts) > 1 else ""

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)

    special = sum(
        c in string.punctuation and c not in "=?&"
        for c in url
    )

    obfuscated = url.count("%")
    length = len(url)

    return {
        "URLLength": length,
        "DomainLength": len(hostname),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": max(0, len(parts) - 2),
        "HasObfuscation": int(obfuscated > 0),
        "NoOfObfuscatedChar": obfuscated,
        "ObfuscationRatio": obfuscated / max(length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(length, 1),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("&"),
        "NoOfOtherSpecialCharsInURL": special,
        "SpacialCharRatioInURL": special / max(length, 1),
        "IsHTTPS": int(parsed.scheme.lower() == "https"),
    }


# ==========================================
# SMS AND EMAIL SCANNER
# ==========================================

def scan_text(text, model, vectorizer, positive_label):

    if model is None or vectorizer is None:
        raise RuntimeError("Required text model files are missing.")

    matrix = vectorizer.transform([text])
    prediction = model.predict(matrix)[0]

    probabilities = model.predict_proba(matrix)[0]
    classes = list(model.classes_)

    predicted_index = classes.index(prediction)
    confidence = float(probabilities[predicted_index]) * 100

    is_positive = str(prediction).lower() in positive_label

    return is_positive, confidence


# ==========================================
# URL SCANNER
# ==========================================

def is_reserved_example_domain(url):
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower().rstrip(".")

    reserved_domains = {
        "example.com",
        "example.org",
        "example.net",
    }

    return hostname in reserved_domains

def scan_url(url):

    if url_model is None or url_features is None:
        raise RuntimeError("URL model files are missing.")

    features = extract_url_features(url)
    columns = list(url_features)

    missing = [
        name for name in columns
        if name not in features
    ]

    if missing:
        raise RuntimeError("Required URL features are missing.")

    X_input = pd.DataFrame(
        [[features[name] for name in columns]],
        columns=columns
    )

    # Handle exact reserved example domains
    if is_reserved_example_domain(url):

        return (
            "NOT FLAGGED",
            "This is a reserved example domain, not a verified website safety result.",
            0.0,
            100.0
        )

    prediction = int(url_model.predict(X_input)[0])

    probabilities = url_model.predict_proba(X_input)[0]
    classes = list(url_model.classes_)

    phishing_score = (
        float(probabilities[classes.index(0)]) * 100
    )

    legitimate_score = (
        float(probabilities[classes.index(1)]) * 100
    )

    if prediction == 0:
        result = "POTENTIALLY PHISHING"
        message = (
            "The experimental model flagged this URL. "
            "Verify it independently before visiting."
        )
    else:
        result = "NOT FLAGGED"
        message = (
            "The model did not flag this URL. "
            "This does not guarantee that the website is safe."
        )

    return result, message, phishing_score, legitimate_score
# ==========================================
# SIGNUP
# ==========================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if session.get("user_id"):
        return redirect(url_for("dashboard"))

    error = None

    if request.method == "POST":
        validate_csrf()

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if password != confirm_password:
            error = "Passwords do not match."
        else:
            try:
                user_id = create_user(name, email, password)

                session.clear()
                session["user_id"] = user_id
                session["user_name"] = name
                generate_csrf_token()

                return redirect(url_for("dashboard"))

            except ValueError as exc:
                error = str(exc)

    return render_template("signup.html", error=error)


# ==========================================
# LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if session.get("user_id"):
        return redirect(url_for("dashboard"))

    error = None

    if request.method == "POST":
        validate_csrf()

        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        user = authenticate_user(email, password)

        if user is None:
            error = "Invalid email address or password."
        else:
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            generate_csrf_token()

            return redirect(url_for("dashboard"))

    return render_template("login.html", error=error)


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout", methods=["POST"])
@login_required
def logout():

    validate_csrf()
    session.clear()

    return redirect(url_for("login"))


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/")
@login_required
def dashboard():

    stats = get_dashboard_stats()
    recent_scans = get_recent_scans(5)

    return render_template(
        "dashboard.html",
        stats=stats,
        recent_scans=recent_scans
    )


# ==========================================
# SCANNER PAGE
# ==========================================

@app.route("/scanner/<scan_type>")
@login_required
def scanner(scan_type):

    if scan_type not in VALID_SCANNERS:
        return redirect(url_for("dashboard"))

    return render_template(
        "scanner.html",
        scan_type=scan_type,
        result=None,
        message=None,
        input_text="",
        error=None,
        confidence=None,
        phishing_score=None,
        legitimate_score=None
    )


# ==========================================
# PROCESS SCAN
# ==========================================


@app.route("/scan/<scan_type>", methods=["POST"])
@login_required
def process_scan(scan_type):

    validate_csrf()

    if scan_type not in VALID_SCANNERS:
        return redirect(url_for("dashboard"))

    input_text = request.form.get("scan_input", "").strip()

    sender_email = request.form.get("sender_email", "").strip()
    email_subject = request.form.get("email_subject", "").strip()

    result = None
    message = None
    error = None

    confidence = None
    phishing_score = None
    legitimate_score = None
    sender_status = None

    if not input_text:
        error = "Please enter something to scan."

    elif scan_type == "url" and len(input_text) > URL_MAX_LENGTH:
        error = "URL must not exceed 2048 characters."

    elif scan_type in {"sms", "email"} and len(input_text) > TEXT_MAX_LENGTH:
        error = "Input must not exceed 5000 characters."

    elif scan_type == "email" and len(email_subject) > 300:
        error = "Email subject must not exceed 300 characters."

    elif scan_type == "email" and len(sender_email) > 254:
        error = "Sender email address is too long."

    else:
        try:

            if scan_type == "sms":

                flagged, confidence = scan_text(
                    input_text,
                    spam_model,
                    spam_vectorizer,
                    {"spam", "1", "true"}
                )

                result = "SPAM" if flagged else "NOT SPAM"

                message = (
                    "The model classified this message as spam."
                    if flagged
                    else "The model did not classify this message as spam."
                )

            elif scan_type == "email":

                # Validate sender email format
                email_pattern = (
                    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
                    r"@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
                    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+$"
                )

                if not re.fullmatch(email_pattern, sender_email):
                    raise ValueError(
                        "Please enter a valid sender email address."
                    )

                sender_status = "Valid email format (identity not verified)"

                # Combine subject and body for text classification
                email_analysis_text = input_text

                if email_subject:
                    email_analysis_text = (
                        "Subject: " + email_subject +
                        "\n" + input_text
                    )

                flagged, confidence = scan_text(
                    email_analysis_text,
                    email_model,
                    email_vectorizer,
                    {"1", "phishing", "spam", "true"}
                )

                result = "PHISHING" if flagged else "LEGITIMATE"

                message = (
                    "The model classified this email as phishing."
                    if flagged
                    else "The model classified this email as legitimate."
                )

            elif scan_type == "url":

                (
                    result,
                    message,
                    phishing_score,
                    legitimate_score
                ) = scan_url(input_text)

            save_scan(
                scan_type=scan_type,
                result=result,
                confidence=confidence,
                phishing_score=phishing_score,
                legitimate_score=legitimate_score
            )

        except ValueError as exc:
            error = str(exc)

        except Exception:
            app.logger.exception("Scan failed")
            error = "The scan could not be completed. Please try again."

    return render_template(
        "scanner.html",
        scan_type=scan_type,
        result=result,
        message=message,
        input_text=input_text,
        sender_email=sender_email,
        email_subject=email_subject,
        sender_status=sender_status,
        error=error,
        confidence=confidence,
        phishing_score=phishing_score,
        legitimate_score=legitimate_score
    )


# ==========================================
# SCAN HISTORY
# ==========================================

@app.route("/history")
@login_required
def history():

    scans = get_all_scans(100)

    return render_template(
        "history.html",
        scans=scans
    )


# ==========================================
# ANALYTICS
# ==========================================

@app.route("/analytics")
@login_required
def analytics():

    stats = get_dashboard_stats()
    scans = get_all_scans(100)

    return render_template(
        "analytics.html",
        stats=stats,
        scans=scans
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

@app.route("/about")
@login_required
def about():

    return render_template("about.html")


# ==========================================
# CLEAR SCAN HISTORY
# ==========================================

@app.route("/history/clear", methods=["POST"])
@login_required
def delete_history():

    validate_csrf()

    clear_history()

    return redirect(url_for("history"))


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(400)
def bad_request(error):
    return "Invalid request. Please refresh the page and try again.", 400


@app.errorhandler(413)
def request_too_large(error):
    return "Request is too large.", 413


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=False)