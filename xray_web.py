import streamlit as st
import tensorflow as tf
import cv2
from PIL import Image, ImageOps
import numpy as np

# ------------------- PAGE CONFIG -------------------
st.set_page_config(
    page_title="Pneumonia Identification System",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Title Section
st.markdown(
    """
    <style>
        .title {
            text-align: center;
            font-size: 38px;
            color: #2C3E50;
            font-weight: 700;
            margin-bottom: 5px;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #7F8C8D;
            margin-bottom: 25px;
        }
        .footer {
            text-align: center;
            font-size: 14px;
            color: #95A5A6;
            margin-top: 60px;
        }
    </style>
    <h1 class="title">🩻 Pneumonia Identification System</h1>
    <p class="subtitle">Upload a Chest X-ray to detect Pneumonia using Deep Learning</p>
    """,
    unsafe_allow_html=True,
)

# Class labels
class_names = ["NORMAL", "PNEUMONIA"]

# Load Model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model/xray_model.hdf5")
    return model

with st.spinner("🔄 Loading AI Model..."):
    model = load_model()


# Prediction function
def import_and_predict(image_data, model):
    size = (180, 180)
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    image = np.asarray(image)
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_reshape = img[np.newaxis, ...]
    prediction = model.predict(img_reshape)
    return prediction


# File Upload UI
uploaded_file = st.file_uploader(
    "📁 Upload Chest X-ray (JPG / JPEG / PNG)",
    type=["jpg", "jpeg", "png"],
)


if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("🧠 Analyzing Image..."):
        predictions = import_and_predict(image, model)
        score = tf.nn.softmax(predictions[0])
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)

    st.markdown("---")

    # Display Result
    st.markdown(
        f"""
        <div style="padding: 20px; border-radius: 12px; background: #F8F9F9; border: 1px solid #D5DBDB;">
            <h2 style="text-align:center; color:#34495E;">Prediction Result</h2>
            <p style="text-align:center; font-size:22px;">
                The model predicts: <b style="color:#2C3E50;">{predicted_class}</b>
            </p>
            <p style="text-align:center; font-size:18px; color:#7D3C98;">
                Confidence: <b>{confidence:.2f}%</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    st.info("👆 Upload an image to begin analysis.")


# Footer
st.markdown(
    """
    <p class="footer">Developed with ❤️ using Streamlit & TensorFlow</p>
    """,
    unsafe_allow_html=True,
)
