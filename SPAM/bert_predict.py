from transformers import pipeline
from deep_translator import GoogleTranslator

# Load BERT spam classifier
classifier = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-sms-spam-detection")

# ✅ Combined Multilingual + Security Keywords
spam_keywords = [
    # English & financial
    "win", "won", "prize", "free", "click", "claim", "register", "congratulations", "gift", "offer", "deal",
    "₹", "$", "recharge", "reward", "otp", "password", "account", "bank", "send", "verify", "security", "urgent",
    "login", "kyc", "ac number", "details", "adhar", "aadhar", "link", "share", "click here", "free recharge",

    # Hindi
    "इनाम", "उपहार", "रिवार्ड", "क्लिक", "पासवर्ड", "लिंक", "बैंक", "ओटीपी",

    # Kannada
    "ಉಡುಗೊರೆ", "ಲೋಟರಿ", "ತಾತ್ಕಾಲಿಕವಾಗಿ", "OTP", "ಬ್ಯಾಂಕ್", "ಅಕೌಂಟ್", "ಕ್ಲಿಕ್", "ಪಾಸ್ವರ್ಡ್", "₹"
]

# ✅ Multilingual spam detection function
def predict_spam_bert(text):
    try:
        # Translate to English
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        processed_text = translated.lower()
    except:
        processed_text = text.lower()

    # Get BERT prediction
    result = classifier(processed_text)[0]
    label = "Spam" if result['label'].lower() == 'spam' else "Not Spam"
    confidence = result['score'] * 100

    # Rule-based override
    matched_keywords = [kw for kw in spam_keywords if kw in processed_text]
    if (len(matched_keywords) >= 1 and label == "Not Spam") or "otp" in processed_text:
        label = "Spam"
        confidence = max(confidence, 92.0)

    return label, confidence
