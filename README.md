Phishing Email Detection Model
A machine learning model that classifies emails as Phishing or Safe using scikit-learn.

What It Does

Trains on a dataset of phishing and legitimate emails
Extracts features from email text (URLs, keywords, patterns)
Classifies emails as "Phishing" or "Safe"
Displays accuracy score and confusion matrix
Tests live predictions on new emails


Requirements

Python 3.7+
scikit-learn
pandas
numpy

Install all dependencies with:
bashpip install scikit-learn pandas numpy

How to Run
bashpython phishing_detector.py
No dataset download needed — data is built into the script.

How It Works
Step 1 — Dataset
50 emails: 25 phishing + 25 legitimate, built into the script.
Step 2 — Feature Extraction
13 manual features (suspicious URLs, urgency words, money mentions, caps ratio, etc.) + 100 TF-IDF text features = 113 total features per email.
Step 3 — Models Trained
Two models trained and compared: Random Forest and Logistic Regression. Best model auto-selected.
Step 4 — Evaluation
Accuracy score, confusion matrix, and full classification report printed.

Results
ModelAccuracyLogistic Regression92.31%Random Forest84.62%
Confusion Matrix (Logistic Regression):

True Negatives (Safe correctly identified): 7
False Positives (Safe wrongly flagged): 0
False Negatives (Phishing missed): 1
True Positives (Phishing caught): 5


Sample Predictions
Email: Hi, please review the attached report before tomorrow's meeting.
Result: SAFE (79.0% confidence)
Email: URGENT: Your bank account is suspended! Click http://bank-secure-verify.xyz NOW!
Result: PHISHING (98.6% confidence)
Email: You have won a FREE vacation! Claim your prize: http://free-trip-winner.com/claim
Result: PHISHING (86.4% confidence)

Project Structure
phishing_detector/
├── phishing_detector.py   # Main script
└── README.md              # This file

Built With

scikit-learn — ML models and evaluation
pandas — data handling
numpy — numerical operations
Python re module — regex feature extraction
