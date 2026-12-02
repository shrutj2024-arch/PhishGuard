# PhishGuard - AI-Based Spam and Phishing Classifier

## About the Project

PhishGuard is a machine learning-based web application designed to detect spam SMS messages, phishing emails, and potentially malicious URLs.

The main objective is to help users identify suspicious digital messages and URLs using machine learning techniques.

## Key Features

- SMS Spam Detection
- Email Phishing Detection
- URL Phishing Detection
- User Login and Signup
- User Authentication
- Dashboard
- Scan History
- Analytics
- Dark Theme Interface

## Technologies Used

- Python
- Flask
- Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Joblib
- SQLite
- HTML
- CSS
- JavaScript

## Machine Learning Models

PhishGuard uses three trained machine learning models:

1. SMS Spam Classification Model
2. Email Phishing Classification Model
3. URL Phishing Classification Model

Trained models are stored in the `models` directory.

## Project Structure

```text
PhishGuard/
|
|-- app.py
|-- database.py
|-- check_url.py
|-- requirements.txt
|-- README.md
|
|-- models/
|-- templates/
|-- static/
|-- training/
|-- database/
```

## Installation and Setup

Follow these steps to run PhishGuard on your local computer.

### 1. Clone the Repository

```bash
git clone https://github.com/shrutj2024-arch/PhishGuard.git
```

### 2. Open the Project Folder

```bash
cd PhishGuard
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

### 7. Open in Browser

Open the following address in your browser:

http://127.0.0.1:5000

## Important Notes

- Python must be installed on your computer.
- Git must be installed to clone the repository.
- The trained machine learning model files are included in the repository.
- Dataset files are not included in the public repository.
- The SQLite database is created locally by the application.

## Project Objective

This project demonstrates the practical application of Artificial Intelligence and Machine Learning in identifying potentially suspicious SMS messages, emails, and URLs.

## Disclaimer

PhishGuard is an educational project. Predictions are automated assessments and do not guarantee that a message or URL is safe.

Email sender address format validation does not independently verify sender identity.

## Developed As

College Minor Project

**Project Name:** PhishGuard - AI-Based Spam and Phishing Classifier

**GitHub Repository:** https://github.com/shrutj2024-arch/PhishGuard
