# PhishGuard - AI-Based Spam and Phishing Classifier

## About the Project

PhishGuard is a machine learning based web application designed to detect spam SMS messages, phishing emails, and potentially malicious URLs.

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

Trained models are stored in the models directory.

## Project Structure

PhishGuard/
|
|-- app.py
|-- database.py
|-- check_url.py
|-- requirements.txt
|-- README.md
|-- models/
|-- templates/
|-- static/
|-- training/
|-- database/

## Installation and Setup

### 1. Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd phishguard