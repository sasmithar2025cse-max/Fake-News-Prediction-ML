
import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="TruthCheck | Fake News Detector",
    page_icon="📰",
    layout="wide"
)

model = joblib.load("fake_news_model.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #60A5FA;
}
.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">📰 TruthCheck</p>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">AI-Powered Fake News Detection System</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("🔍 Analyze a News Article")

news = st.text_area(
    "Paste your news article below",
    height=250,
    placeholder="Enter or paste the complete news article..."
)

if st.button("🔎 Analyze News", use_container_width=True):

    if not news.strip():
        st.warning("Please enter a news article.")

    else:
        cleaned = clean_text(news)

        if not cleaned:
            st.warning("Please enter valid news text.")
        else:
            prediction = model.predict([cleaned])[0]
            probabilities = model.predict_proba([cleaned])[0]

            st.subheader("Prediction Result")

            if prediction == 0:
                st.error("⚠️ FAKE NEWS")
                confidence = probabilities[0] * 100
            else:
                st.success("✅ REAL NEWS")
                confidence = probabilities[1] * 100

            st.metric("Model Confidence", f"{confidence:.2f}%")
            st.progress(float(confidence / 100))

st.divider()

st.subheader("About This Project")
st.write("""
TruthCheck uses Natural Language Processing (NLP), TF-IDF
vectorization and Logistic Regression to classify news articles
as Fake or Real based on patterns learned from the training dataset.
""")

st.caption(
    "Academic Internship Project | Machine Learning | "
    "Predictions are not independent verification of news authenticity."
)
