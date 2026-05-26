import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)
import re
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# STEP 1: Dataset
# Using a built-in synthetic dataset that mimics real patterns
# In production: replace with Kaggle Phishing Email dataset
# ============================================================

phishing_emails = [
    "Urgent: Your account has been suspended. Click here to verify your identity immediately: http://paypa1-secure.com/verify",
    "Congratulations! You have won $1,000,000. Send your bank details to claim your prize now!",
    "Dear user, your password will expire in 24 hours. Update it here: http://secure-login-update.xyz/reset",
    "ALERT: Suspicious login detected on your account. Verify now: http://amaz0n-security.net/login",
    "Your PayPal account is limited. Please confirm your information: http://paypal-confirm.ru/secure",
    "FREE iPhone 15 giveaway! You are selected. Click: http://free-iphone-winner.com/claim",
    "Final notice: Your tax refund of $3,200 is pending. Submit details: http://irs-refund.net/claim",
    "Your Netflix subscription has expired. Renew now to avoid losing access: http://netf1ix-renew.com",
    "Bank of America Security Alert: Unusual activity detected. Verify: http://bofa-secure.xyz/confirm",
    "Dear customer, click the link below to update your billing information or your account will be closed",
    "You have a pending wire transfer. Confirm your identity: http://wire-transfer-secure.net",
    "Microsoft Account: Verify your identity or lose access: http://microsoftsupport-login.com",
    "Claim your lottery winnings! Wire $500 fee to release $50,000 prize money immediately",
    "Your DHL package is held. Pay customs fee here: http://dhl-customs-fee.com/pay",
    "URGENT: IRS Final Notice - You owe back taxes. Call 1-800-FAKE-IRS or face arrest",
    "Your Apple ID has been disabled. Verify now: http://apple-id-secure.co/verify",
    "Exclusive offer: Make $5000/week from home. Limited spots available. Act now!",
    "Security breach detected. Reset your password immediately: http://google-security-alert.xyz",
    "Your Dropbox files will be deleted. Confirm account: http://dropbox-confirm.net/login",
    "Job offer: Work from home, earn $800/day. No experience needed. Reply with your details",
    "Invoice #INV-2847 attached. Please verify and confirm payment details to avoid late fees",
    "Your crypto wallet has been compromised. Secure it now: http://crypto-secure-wallet.com",
    "Congratulations! Your email was selected for a $500 Amazon gift card. Claim here",
    "FINAL WARNING: Legal action pending. Settle your debt or face prosecution immediately",
    "Your social security number has been suspended. Call immediately: 1-888-SCAM-NOW",
]

legitimate_emails = [
    "Hi John, please find attached the meeting agenda for tomorrow's 10am standup.",
    "The quarterly report is ready for review. I've shared it in the Google Drive folder.",
    "Just a reminder that the team lunch is scheduled for Friday at 12:30pm at the usual place.",
    "Can you take a look at the pull request I submitted? There are a few things I'd like your feedback on.",
    "The client presentation went well today. They were happy with the proposed timeline.",
    "Your package has been shipped. Expected delivery: Thursday, May 29. Tracking: 1Z999AA10123456784",
    "Hi, I wanted to follow up on our conversation from last week about the project proposal.",
    "The new software update is available. Please update your system during off-hours this weekend.",
    "Team outing next Saturday! RSVP by Wednesday so we can book the venue. Details attached.",
    "Your monthly bank statement for April 2026 is now available in your online banking portal.",
    "Thanks for attending the webinar yesterday. Here are the slides and recording link.",
    "The budget proposal for Q3 needs your approval by end of day. Let me know if you have questions.",
    "Happy birthday! Hope you have a wonderful day. Looking forward to celebrating with you.",
    "The code review comments have been addressed. The PR is ready to merge when you get a chance.",
    "Reminder: Annual performance reviews start next month. Please complete your self-assessment form.",
    "Your dentist appointment is confirmed for June 3rd at 2:00 PM. Reply to reschedule.",
    "The library book you reserved is available for pickup. It will be held for 7 days.",
    "We have updated our privacy policy. No action required. View the changes on our website.",
    "Your flight booking confirmation: AA1234, June 10, New York to Chicago. Check-in opens 24hrs before.",
    "Here is the invoice for last month's consulting services as we discussed. Payment due in 30 days.",
    "The server maintenance is scheduled for Sunday 2-4 AM. Expect brief downtime.",
    "Welcome to the team! Your onboarding materials are attached. First day is June 1st.",
    "Can we reschedule our 3pm call to 4pm? I have a conflict that just came up.",
    "The grocery delivery is confirmed for Saturday between 2-4pm. Order summary attached.",
    "Your annual subscription has been renewed. Thank you for being a loyal customer.",
]

# Build DataFrame
emails = phishing_emails + legitimate_emails
labels = [1] * len(phishing_emails) + [0] * len(legitimate_emails)  # 1=Phishing, 0=Safe

df = pd.DataFrame({"email": emails, "label": labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print("=" * 60)
print("PHISHING EMAIL DETECTION MODEL")
print("=" * 60)
print(f"\nDataset: {len(df)} emails")
print(f"  Phishing : {sum(labels == 1 for labels in df['label'])} emails")
print(f"  Safe     : {sum(labels == 0 for labels in df['label'])} emails")

# ============================================================
# STEP 2: Feature Extraction
# ============================================================

def extract_features(email_text):
    """Extract URL and keyword features from email text."""
    features = {}
    
    # URL features
    urls = re.findall(r'http[s]?://\S+', email_text)
    features['url_count'] = len(urls)
    features['has_ip_in_url'] = int(bool(re.search(r'http[s]?://\d+\.\d+\.\d+\.\d+', email_text)))
    features['has_suspicious_tld'] = int(bool(re.search(r'\.(xyz|ru|tk|click|loan|zip|top|gq)\b', email_text)))
    features['has_number_in_domain'] = int(bool(re.search(r'http[s]?://[a-zA-Z]*\d+[a-zA-Z]*\.\w+', email_text)))
    
    # Text features
    text_lower = email_text.lower()
    features['has_urgent'] = int(any(w in text_lower for w in ['urgent', 'immediately', 'asap', 'final notice', 'warning']))
    features['has_money'] = int(bool(re.search(r'\$[\d,]+|\d+,\d{3}', email_text)))
    features['has_free'] = int('free' in text_lower)
    features['has_winner'] = int(any(w in text_lower for w in ['winner', 'won', 'congratulations', 'selected', 'prize']))
    features['has_verify'] = int(any(w in text_lower for w in ['verify', 'confirm', 'validate', 'update your']))
    features['has_account_threat'] = int(any(w in text_lower for w in ['suspended', 'disabled', 'expired', 'will be closed', 'limited']))
    features['exclamation_count'] = email_text.count('!')
    features['text_length'] = len(email_text)
    features['caps_ratio'] = sum(1 for c in email_text if c.isupper()) / max(len(email_text), 1)
    
    return features

# Extract manual features
feature_dicts = [extract_features(email) for email in df['email']]
feature_df = pd.DataFrame(feature_dicts)

print(f"\n[Features Extracted]: {feature_df.shape[1]} manual features per email")

# TF-IDF text features
tfidf = TfidfVectorizer(max_features=100, stop_words='english', ngram_range=(1, 2))
tfidf_features = tfidf.fit_transform(df['email']).toarray()
tfidf_df = pd.DataFrame(tfidf_features, columns=[f"tfidf_{i}" for i in range(tfidf_features.shape[1])])

print(f"[TF-IDF Features]   : {tfidf_df.shape[1]} text features")

# Combine all features
X = pd.concat([feature_df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)
y = df['label']

print(f"[Total Features]    : {X.shape[1]} combined features")

# ============================================================
# STEP 3: Train/Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"\nTrain set: {len(X_train)} | Test set: {len(X_test)}")

# ============================================================
# STEP 4: Train Models
# ============================================================

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    results[name] = {"model": model, "accuracy": acc, "confusion_matrix": cm, "predictions": y_pred}

# ============================================================
# STEP 5: Results
# ============================================================

best_model_name = max(results, key=lambda k: results[k]["accuracy"])
best = results[best_model_name]

print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

for name, res in results.items():
    marker = " ← BEST" if name == best_model_name else ""
    print(f"\n{name}{marker}")
    print(f"  Accuracy: {res['accuracy'] * 100:.2f}%")
    
    cm = res['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()
    print(f"  True Negatives  (Safe correctly identified)    : {tn}")
    print(f"  False Positives (Safe wrongly flagged)         : {fp}")
    print(f"  False Negatives (Phishing missed)              : {fn}")
    print(f"  True Positives  (Phishing correctly caught)    : {tp}")

print(f"\n{'='*60}")
print(f"BEST MODEL: {best_model_name}")
print(f"ACCURACY  : {best['accuracy'] * 100:.2f}%")
print(f"{'='*60}")

print(f"\nConfusion Matrix ({best_model_name}):")
print(f"              Predicted Safe  Predicted Phishing")
cm = best['confusion_matrix']
print(f"Actual Safe        {cm[0][0]:^14} {cm[0][1]:^18}")
print(f"Actual Phishing    {cm[1][0]:^14} {cm[1][1]:^18}")

print(f"\nClassification Report ({best_model_name}):")
print(classification_report(y_test, best['predictions'], target_names=["Safe", "Phishing"]))

# ============================================================
# STEP 6: Live Demo — Test New Emails
# ============================================================

def predict_email(email_text, model, tfidf_vectorizer):
    """Predict whether a new email is phishing or safe."""
    manual = pd.DataFrame([extract_features(email_text)])
    tfidf_feat = pd.DataFrame(
        tfidf_vectorizer.transform([email_text]).toarray(),
        columns=[f"tfidf_{i}" for i in range(tfidf_vectorizer.transform([email_text]).toarray().shape[1])]
    )
    features = pd.concat([manual, tfidf_feat], axis=1)
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0]
    label = "PHISHING" if pred == 1 else "SAFE"
    confidence = prob[pred] * 100
    return label, confidence

test_cases = [
    "Hi, please review the attached report before tomorrow's meeting.",
    "URGENT: Your bank account is suspended! Click http://bank-secure-verify.xyz NOW!",
    "Your Amazon order #112-3456789 has shipped. Estimated delivery: Friday.",
    "You have won a FREE vacation! Claim your prize: http://free-trip-winner.com/claim",
]

print("\n" + "=" * 60)
print("LIVE PREDICTION DEMO")
print("=" * 60)
best_model = results[best_model_name]["model"]
for email in test_cases:
    label, confidence = predict_email(email, best_model, tfidf)
    print(f"\nEmail   : {email[:70]}{'...' if len(email) > 70 else ''}")
    print(f"Result  : {label} ({confidence:.1f}% confidence)")

print("\n✓ Model training complete.")