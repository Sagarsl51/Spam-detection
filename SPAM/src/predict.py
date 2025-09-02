# predict.py
import joblib
import re
import string

# Load model and vectorizer
model = joblib.load("model.joblib")
vectorizer = joblib.load("vectorizer.joblib")

def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text

def predict_spam(text):
    text = clean_text(text)
    text_vector = vectorizer.transform([text])
    prediction_prob = model.predict_proba(text_vector)[0]

    spam_prob = prediction_prob[1]  # Assuming label 1 is spam
    label = "Spam" if spam_prob >= 0.80 else "Not Spam"  # Adjusted threshold

    return label, spam_prob * 100
