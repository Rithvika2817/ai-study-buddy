import streamlit as st
import pandas as pd
import joblib
import random
import matplotlib.pyplot as plt
import google.generativeai as genai

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="🎓 AI Study Buddy", layout="centered")

# -------------------------------
# CUSTOM TITLE STYLE
# -------------------------------
st.markdown("""
<style>
.big-title {
    font-size:45px;
    font-weight:bold;
    text-align:center;
    color:#4CAF50;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-title">🎓 AI Study Buddy 🤖</p>', unsafe_allow_html=True)
st.write("Your Smart, Funny & Friendly Learning Assistant 😎📚")

# -------------------------------
# NAVIGATION MENU
# -------------------------------
menu = st.radio(
    "Choose Feature 👇",
    ["📊 Prediction", "🤖 AI Chatbot", "📝 Quiz"]
)

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("performance_model.pkl")

model = load_model()

# =====================================================
# 📊 PREDICTION SECTION
# =====================================================
if menu == "📊 Prediction":

    st.header("📊 Student Performance Prediction")

    study_hours = st.number_input("📚 Study Hours per Day", 0, 15)
    attendance = st.number_input("🏫 Attendance (%)", 0, 100)
    previous_marks = st.number_input("📝 Previous Marks", 0, 100)

    if st.button("🚀 Predict My Future"):

        input_data = pd.DataFrame(
            [[study_hours, attendance, previous_marks]],
            columns=["study_hours", "attendance", "previous_marks"]
        )

        result = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("🔮 Prediction Result")

        if result == 1:
            st.success("🎉 You are likely to PASS! Superstar Mode Activated! 🌟")
        else:
            st.error("😬 You might FAIL... But don’t worry, we fix this together! 💪")

        st.write(f"📈 Confidence Level: {round(probability*100,2)}%")

        # Feature Importance Graph
        st.subheader("📊 What Affects Your Result Most?")

        importance = model.feature_importances_
        features = ["Study Hours", "Attendance", "Previous Marks"]

        fig, ax = plt.subplots()
        ax.bar(features, importance)
        ax.set_ylabel("Importance Score")
        ax.set_title("Feature Importance")
        st.pyplot(fig)

        # Motivation
        quotes = [
            "Success is the sum of small efforts repeated daily. 💡",
            "Study smart, not just hard. 🧠",
            "Dream big. Study bigger. 🚀",
            "Today’s effort is tomorrow’s success. 🎯",
            "Your future is created by what you do today. 📖"
        ]

        st.subheader("💬 Motivation Boost")
        st.info(random.choice(quotes))
# =====================================================
# 🤖 GEMINI AI CHATBOT SECTION
# =====================================================
elif menu == "🤖 AI Chatbot":

    st.header("🤖 AI Study Chatbot (Gemini Powered)")

    api_key = st.text_input("🔑 Enter your Gemini API Key", type="password")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    user_input = st.chat_input("Ask me anything about studies 📚")

    if user_input and api_key:

        st.session_state.messages.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        try:
            # Configure Gemini
            genai.configure(api_key=api_key)

            model = genai.GenerativeModel("gemini-pro")

            response = model.generate_content(user_input)

            reply = response.text

            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.chat_message("assistant").write(reply)

        except Exception as e:
            st.error(f"Error: {e}")

    elif user_input and not api_key:
        st.warning("Please enter your Gemini API key first.")
# =====================================================
# 📝 QUIZ SECTION
# =====================================================
elif menu == "📝 Quiz":

    st.header("📝 Quick Study Quiz")

    score = 0

    q1 = st.radio(
        "1️⃣ Python is a ____ language?",
        ["Low-level", "High-level", "Assembly", "Binary"]
    )

    q2 = st.radio(
        "2️⃣ Which is used for ML in Python?",
        ["Flask", "React", "Scikit-learn", "HTML"]
    )

    q3 = st.radio(
        "3️⃣ Streamlit is mainly used for?",
        ["Game development", "Web apps", "Database", "Hardware"]
    )

    if st.button("🎯 Submit Quiz"):

        if q1 == "High-level":
            score += 1
        if q2 == "Scikit-learn":
            score += 1
        if q3 == "Web apps":
            score += 1

        st.success(f"Your Score: {score}/3")

        if score == 3:
            st.balloons()
            st.write("🔥 Genius Mode Activated!")
        elif score == 2:
            st.write("👏 Good Job! Keep improving!")
        else:
            st.write("📚 More practice needed. You got this!")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.write("Made with ❤️ using AI & Machine Learning")