import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# ---------- توابع ----------
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()

def load_faq():
    try:
        with open("faq.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def build_model(faq_data):
    questions = [preprocess(item["question"]) for item in faq_data]
    answers = [item["answer"] for item in faq_data]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(questions)
    return vectorizer, X, answers

def get_response(user_input, vectorizer, X, answers):
    user_vec = vectorizer.transform([preprocess(user_input)])
    similarities = cosine_similarity(user_vec, X)
    best_index = similarities.argmax()
    best_score = similarities[0, best_index]

    if best_score > 0.2:
        return answers[best_index]
    else:
        return "🤖 متاسفم، جواب این سؤال موجود نیست."

# ---------- بارگذاری FAQ ----------
faq_data = load_faq()
vectorizer, X, answers = build_model(faq_data)

# ---------- رابط کاربری Streamlit ----------
st.title("🤖 چت‌بات FAQ دانشگاه")
st.write("سؤال خود را وارد کنید و پاسخ دریافت کنید:")

user_input = st.text_input("سؤال:")

if st.button("ارسال"):
    if user_input.strip() != "":
        response = get_response(user_input, vectorizer, X, answers)
        st.write(f"**پاسخ:** {response}")
