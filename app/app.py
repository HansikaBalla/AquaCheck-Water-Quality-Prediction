
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AquaCheck | Water Quality",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "water_quality_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101b2d, #142b40);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #e8f6ff !important;
}

p, label, .stMarkdown {
    color: #d4e7f2;
}

.hero {
    background: linear-gradient(110deg, #075985, #087ca7);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #e0f2fe;
    font-size: 17px;
}

.result-card {
    padding: 24px;
    border-radius: 15px;
    text-align: center;
    margin: 10px 0;
}

.safe {
    background: #123e36;
    border: 1px solid #20a779;
}

.unsafe {
    background: #48252c;
    border: 1px solid #e35d6a;
}

.result-card h2 {
    margin: 5px;
    font-size: 27px;
}

.result-card p {
    margin: 0;
}

.stButton > button {
    width: 100%;
    height: 52px;
    background: linear-gradient(90deg, #0784a9, #06a6c9);
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 17px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #06a6c9;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #1d3448;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #34536b;
}

div[data-testid="stMetricValue"] {
    color: #67d5f5;
}

hr {
    border-color: #34536b;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>💧 AquaCheck</h1>
    <p>AI-Based Water Quality Prediction System</p>
    <p>Intelligent analysis of water quality parameters
    using machine learning.</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Educational screening tool only. "
    "Predictions do not replace certified laboratory testing."
)

# ==========================================
# 4. INPUT SECTION
# ==========================================

st.header("🔬 Enter Water Quality Parameters")

st.write(
    "Enter the nine water-quality measurements below "
    "to obtain a machine-learning prediction."
)

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input(
        "pH",
        min_value=0.0,
        max_value=14.0,
        value=7.0,
        step=0.1
    )

    hardness = st.number_input(
        "Hardness",
        min_value=0.0,
        value=150.0
    )

    solids = st.number_input(
        "Solids",
        min_value=0.0,
        value=20000.0
    )

with col2:
    chloramines = st.number_input(
        "Chloramines",
        min_value=0.0,
        value=7.0
    )

    sulfate = st.number_input(
        "Sulfate",
        min_value=0.0,
        value=300.0
    )

    conductivity = st.number_input(
        "Conductivity",
        min_value=0.0,
        value=400.0
    )

with col3:
    organic_carbon = st.number_input(
        "Organic Carbon",
        min_value=0.0,
        value=10.0
    )

    trihalomethanes = st.number_input(
        "Trihalomethanes",
        min_value=0.0,
        value=60.0
    )

    turbidity = st.number_input(
        "Turbidity",
        min_value=0.0,
        value=3.0
    )

st.divider()

# ==========================================
# 5. PREDICTION
# ==========================================

if st.button("🔍 Predict Water Quality"):

    input_data = pd.DataFrame([{
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity
    }])

    try:
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        # Match probabilities to actual class labels
        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        potable_probability = (
            class_probabilities.get(1, 0) * 100
        )

        nonpotable_probability = (
            class_probabilities.get(0, 0) * 100
        )

        predicted_probability = (
            class_probabilities[prediction] * 100
        )

        st.divider()
        st.header("📊 Prediction Results")

        # Prediction result card
        if prediction == 1:
            st.markdown(f"""
            <div class="result-card safe">
                <h2>💧 POTABLE</h2>
                <p>Model Prediction: Potable Class</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card unsafe">
                <h2>⚠️ NON-POTABLE</h2>
                <p>Model Prediction: Non-Potable Class</p>
            </div>
            """, unsafe_allow_html=True)

        # Probability metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Potable Probability",
                f"{potable_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Non-Potable Probability",
                f"{nonpotable_probability:.2f}%"
            )

        with col3:
            st.metric(
                "Predicted Class Probability",
                f"{predicted_probability:.2f}%"
            )

        st.caption(
            "These are model-estimated probabilities, not "
            "certified measurements of water safety."
        )

        # Probability chart
        st.subheader("Probability Comparison")

        probability_data = pd.DataFrame({
            "Class": ["Potable", "Non-Potable"],
            "Probability (%)": [
                potable_probability,
                nonpotable_probability
            ]
        })

        st.bar_chart(
            probability_data.set_index("Class"),
            horizontal=True
        )

        # Input summary
        with st.expander("View entered water-quality parameters"):
            st.dataframe(
                input_data.T.rename(columns={0: "Input Value"}),
                use_container_width=True
            )

        st.warning(
            "Important: This is an educational ML prediction. "
            "Do not use this result alone to decide whether water "
            "is safe to drink. Laboratory testing is necessary."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ==========================================
# 6. PROJECT INFORMATION
# ==========================================

st.divider()

st.header("📌 About AquaCheck")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    **Project Details**

    - Project: AquaCheck
    - Domain: Artificial Intelligence and Machine Learning
    - Algorithm: Tuned Random Forest
    - Dataset: Water Potability Dataset
    - Input Features: 9
    """)

with col2:
    st.markdown("""
    **Technologies Used**

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Joblib
    - Machine Learning
    """)

with st.expander("Understand the prediction classes"):
    st.write("""
    - **Class 0:** Non-potable according to the dataset label.
    - **Class 1:** Potable according to the dataset label.

    The model learns from historical labelled samples.
    Its output is a prediction, not a laboratory water-quality test.
    """)

# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "AquaCheck | Machine Learning Academic Project | "
    "Water Quality Prediction System"
)
