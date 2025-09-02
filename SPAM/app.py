import streamlit as st
from bert_predict import predict_spam_bert

st.set_page_config(page_title="SMS Spam Detector", page_icon="✉️")
st.title("📩 SMS Spam Detection")
st.write("Type a message below to check if it's **Spam** or **Not Spam**.")

# Text input from user
user_input = st.text_area("✉️ Enter your message here:")

# Prediction on button click
if st.button("🔍 Check Message"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message to analyze.")
    else:
        label, confidence = predict_spam_bert(user_input)
        if label == "Spam":
            st.error(f"🚨 This message is **SPAM**.\n\n🔢 Confidence: **{confidence:.2f}%**")
        else:
            st.success(f"✅ This message is **Not Spam**.\n\n🔢 Confidence: **{confidence:.2f}%**")
