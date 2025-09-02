import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'http\S+|www\S+|[^a-zA-Z]', ' ', text)  # remove links, symbols
    text = text.lower()
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text
