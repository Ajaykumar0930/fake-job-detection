import streamlit as st
import pickle
import os

# Load files
base_path = os.path.dirname(__file__)
model = pickle.load(open(os.path.join(base_path, "model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(base_path, "vectorizer.pkl"), "rb"))

# Page config
st.set_page_config(page_title="Fake Job Detector", page_icon="🕵️", layout="centered")

# Title
st.title("🕵️ Fake Job Posting Detection System")
st.markdown("### Detect whether a job posting is real or fake using AI")

# Input
user_input = st.text_area("📄 Enter Job Description", height=200)

# Button
if st.button("🔍 Analyze"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter job description")
    else:
        vec = vectorizer.transform([user_input])
        result = model.predict(vec)

        st.subheader("Result:")
        if result[0] == 1:
            st.error("🚨 This looks like a FAKE job posting")
        else:
            st.success("✅ This looks like a REAL job posting")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Machine Learning")