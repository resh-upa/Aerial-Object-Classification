
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AeroVision AI | Aerial Intelligence",
    page_icon="🛰️",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #07111f, #101c32);
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

.hero {
    padding: 35px;
    border-radius: 20px;
    background: linear-gradient(120deg, #10243e, #172e4d);
    border: 1px solid #29476a;
    margin-bottom: 25px;
}

.hero h1 {
    color: #eaf4ff;
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    color: #9db9d8;
    font-size: 17px;
}

.section {
    color: #70b8ff;
    font-size: 22px;
    font-weight: bold;
    margin-top: 20px;
}

.panel {
    background: #111e31;
    border: 1px solid #263b56;
    padding: 22px;
    border-radius: 15px;
}

.result {
    background: #102e2b;
    border: 1px solid #22665b;
    padding: 22px;
    border-radius: 15px;
    color: #67e8b5;
    font-size: 24px;
    font-weight: bold;
}

.small {
    color: #91a8c3;
    font-size: 14px;
}

div.stButton > button {
    background: linear-gradient(90deg, #1685e8, #38bdf8);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    min-height: 48px;
    width: 100%;
}

div.stButton > button:hover {
    background: #38bdf8;
    color: #07111f;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🛰️ AeroVision AI</h1>
    <p>Intelligent Aerial Object Classification System</p>
    <p>
        Detect and classify aerial images using Deep Learning.
        Identify whether an uploaded image contains a Bird or a Drone.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- PROJECT OVERVIEW ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="panel">
    <h3>🧠 Deep Learning</h3>
    <p class="small">CNN-based image classification</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="panel">
    <h3>🦅 Bird Detection</h3>
    <p class="small">Recognizes bird images</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="panel">
    <h3>🚁 Drone Detection</h3>
    <p class="small">Recognizes drone images</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="section">Image Classification</div>',
            unsafe_allow_html=True)

left, right = st.columns([1, 1])

with left:
    st.markdown("### Upload Image")

    model_choice = st.selectbox(
        "Choose Classification Model",
        ["Custom CNN", "MobileNetV2"]
    )

    uploaded_file = st.file_uploader(
        "Upload a bird or drone image",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown(
        '<p class="small">Supported formats: JPG, JPEG, PNG</p>',
        unsafe_allow_html=True
    )

    predict_button = st.button("🔍 Analyze Image")

with right:
    st.markdown("### Image Preview")

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_container_width=True)
    else:
        st.info("Upload an image to begin analysis.")

# ---------------- PREDICTION ----------------

if uploaded_file and predict_button:

    model_files = {
        "Custom CNN": "models/custom_cnn.keras",
        "MobileNetV2": "models/mobilenetv2.keras"
    }

    model_path = Path(model_files[model_choice])

    if not model_path.exists():
        st.error(f"Model file not found: {model_path}")
    else:
        with st.spinner("AI model is analyzing the image..."):

            model = load_model(str(model_path))

            image = Image.open(uploaded_file).convert("RGB")
            image = image.resize((224, 224))

            img_array = np.array(image, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)

            prediction = float(model.predict(img_array, verbose=0)[0][0])
            st.write("Raw model output:", prediction)

            if prediction >= 0.5:
                label = "Drone"
                confidence = prediction * 100
            else:
                label = "Bird"
                confidence = (1 - prediction) * 100

        st.markdown("---")
        st.markdown('<div class="section">Analysis Results</div>',
                    unsafe_allow_html=True)

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.markdown(f"""
            <div class="result">
            Prediction: {label}
            </div>
            """, unsafe_allow_html=True)

        with result_col2:
            st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.progress(int(confidence))

        st.write(f"**Selected Model:** {model_choice}")

        st.success("Image analysis completed successfully.")

elif predict_button and not uploaded_file:
    st.warning("Please upload an image before clicking Analyze Image.")

# ---------------- MODEL COMPARISON DASHBOARD ----------------

st.markdown("---")
st.markdown('<div class="section">📊 Model Performance Dashboard</div>',
            unsafe_allow_html=True)

st.write("Evaluation on 215 unseen test images.")

metrics_data = {
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Custom CNN": [84.19, 84.88, 77.66, 81.11],
    "MobileNetV2": [97.67, 97.85, 96.81, 97.33]
}

import pandas as pd

df = pd.DataFrame(metrics_data).set_index("Metric")

st.dataframe(
    df.style.format("{:.2f}%"),
    use_container_width=True
)

st.markdown("### Accuracy Comparison")

chart_data = pd.DataFrame({
    "Model": ["Custom CNN", "MobileNetV2"],
    "Accuracy": [84.19, 97.67]
})

st.bar_chart(chart_data.set_index("Model"))

st.markdown("### Confusion Matrices")

cnn_col, mobile_col = st.columns(2)

with cnn_col:
    st.subheader("Custom CNN")
    st.write("Rows = Actual | Columns = Predicted")
    st.dataframe(
        pd.DataFrame(
            [[108, 13], [21, 73]],
            index=["Bird", "Drone"],
            columns=["Bird", "Drone"]
        )
    )

with mobile_col:
    st.subheader("MobileNetV2")
    st.write("Rows = Actual | Columns = Predicted")
    st.dataframe(
        pd.DataFrame(
            [[119, 2], [3, 91]],
            index=["Bird", "Drone"],
            columns=["Bird", "Drone"]
        )
    )

st.markdown("### Project Conclusion")

st.success(
    "MobileNetV2 achieved 97.67% test accuracy, "
    "outperforming Custom CNN at 84.19%. "
    "MobileNetV2 is the better-performing model "
    "for this Bird vs Drone classification task."
)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#91a8c3;">
    <h4>AeroVision AI</h4>
    <p>Bird vs Drone Classification using Deep Learning</p>
    <p>Internship Project | Custom CNN & MobileNetV2</p>
</div>
""", unsafe_allow_html=True)
