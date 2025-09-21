import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model(r"C:\Users\SEIRA ELSA BIJU\Desktop\project\models\trashnet_mobilenetv2_updated.h5")

# Define class labels
class_labels = ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]

# Streamlit UI
st.title("♻️ Smart Waste Segregation Classifier")
st.write("Upload an image or use your webcam to classify waste.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# Webcam input (works on laptop/phone with camera)
camera_input = st.camera_input("Take a picture")

# Prediction function
def predict(img):
    img = img.resize((224, 224))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array, verbose=0)
    index = np.argmax(pred, axis=1)[0]
    confidence = np.max(pred) * 100
    return class_labels[index], confidence

# If file uploaded
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    label, confidence = predict(image)
    st.success(f"Prediction: {label} ({confidence:.2f}%)")

# If camera used
elif camera_input is not None:
    image = Image.open(camera_input).convert("RGB")
    st.image(image, caption="Captured Image", use_column_width=True)
    label, confidence = predict(image)
    st.success(f"Prediction: {label} ({confidence:.2f}%)")
