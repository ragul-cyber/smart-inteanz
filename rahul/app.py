import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from groq import Groq
import os
from dotenv import load_dotenv

# ==============================
# Load Environment Variables
# ==============================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = Groq(api_key=GROQ_API_KEY)

# ==============================
# Streamlit Page Config
# ==============================
st.set_page_config(
    page_title="HemoScan AI",
    page_icon="🩸",
    layout="wide"
)

# ==============================
# Custom CSS Styling
# ==============================
st.markdown("""
<style>
.big-title {
    font-size:36px !important;
    font-weight:700;
    color:#C62828;
}
.sub-title {
    font-size:18px !important;
    color:#555;
}
.card {
    padding:20px;
    border-radius:12px;
    background-color:#F8F9FA;
    box-shadow:0px 4px 12px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

# ==============================
# Header Section
# ==============================
st.markdown("<div class='big-title'>🩸 HemoScan AI</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Anemia Detection & Risk Analysis System</div>", unsafe_allow_html=True)
st.markdown("---")

# ==============================
# Sidebar Input Section
# ==============================
st.sidebar.header("📋 Enter CBC Parameters")

age = st.sidebar.slider("Age", 1, 100, 25)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

hemoglobin = st.sidebar.number_input("Hemoglobin (g/dL)", 5.0, 20.0, 12.0)
rbc = st.sidebar.number_input("RBC Count (million cells/mcL)", 2.0, 6.5, 4.5)
mcv = st.sidebar.number_input("MCV (fL)", 60.0, 120.0, 85.0)
mch = st.sidebar.number_input("MCH (pg)", 15.0, 40.0, 28.0)
mchc = st.sidebar.number_input("MCHC (g/dL)", 25.0, 40.0, 33.0)

# Encode gender
gender_encoded = 1 if gender == "Male" else 0

# ==============================
# Simple Rule-Based Classification
# ==============================
def classify_anemia(hb, gender):
    if gender == "Male":
        threshold = 13
    else:
        threshold = 12
    
    if hb >= threshold:
        return "Normal"
    elif hb >= 10:
        return "Mild Anemia"
    elif hb >= 7:
        return "Moderate Anemia"
    else:
        return "Severe Anemia"

classification = classify_anemia(hemoglobin, gender)

# ==============================
# Risk Score Calculation
# ==============================
risk_score = max(0, (13 - hemoglobin) * 10)
risk_score = min(risk_score, 100)

# ==============================
# Layout Columns
# ==============================
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🧪 Anemia Classification")
    st.markdown(f"<div class='card'><h3>{classification}</h3></div>", unsafe_allow_html=True)

with col2:
    st.markdown("### 📊 Risk Score")
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        title={'text': "Anemia Risk (%)"},
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': "red"}}
    ))
    st.plotly_chart(fig, use_container_width=True)

# ==============================
# AI Medical Explanation Section
# ==============================
st.markdown("---")
st.markdown("## 🤖 AI Medical Decision Support")

if st.button("Generate AI Clinical Explanation"):

    prompt = f"""
    Patient Details:
    Age: {age}
    Gender: {gender}
    Hemoglobin: {hemoglobin}
    RBC: {rbc}
    MCV: {mcv}
    MCH: {mch}
    MCHC: {mchc}

    Classification: {classification}

    Provide:
    - Clinical interpretation
    - Possible causes
    - Recommended tests
    - Lifestyle suggestions
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.4
    )

    ai_response = response.choices[0].message.content
    st.success(ai_response)

# ==============================
# Prediction Accuracy Demo Section
# ==============================
st.markdown("---")
st.markdown("## 📈 Model Accuracy Evaluation (Prototype Demo)")

# Generate synthetic training data
np.random.seed(42)
data_size = 200

X = np.random.rand(data_size, 5)
y = np.where(X[:,0] < 0.5, 1, 0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.info(f"Prototype Model Accuracy: {round(accuracy * 100, 2)}%")

# ==============================
# Footer
# ==============================
st.markdown("---")
st.caption("HemoScan AI © 2026 | AI-based Clinical Decision Support Prototype")