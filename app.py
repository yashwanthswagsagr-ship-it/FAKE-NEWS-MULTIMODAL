import streamlit as st
import torch
from PIL import Image
import cv2
import numpy as np
import shap

from dataset.tokenizer import tokenizer
from dataset.image_transforms import image_transform
from models.multimodal_model import MultimodalModel

from explainability.gradcam_explainer import generate_gradcam
from explainability.shap_explainer import explain_text


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# LOAD MODEL
# -----------------------------
model = MultimodalModel()
model.load_state_dict(torch.load("multimodal_fake_news_model.pth", map_location=device))
model.to(device)
model.eval()


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Multimodal Fake News Detector",
    layout="wide"
)

st.title("📰 Multimodal Fake News Detection")
st.write("Upload a news image and enter the news text to detect if it is **Fake or Real**.")


# -----------------------------
# INPUT
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    text = st.text_area("Enter News Text")

with col2:
    image_file = st.file_uploader(
        "Upload News Image",
        type=["jpg", "png", "jpeg"]
    )


# -----------------------------
# PREDICT
# -----------------------------
if st.button("Detect Fake News"):

    if text and image_file:

        image = Image.open(image_file).convert("RGB")

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        image_tensor = image_transform(image).unsqueeze(0).to(device)

        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        with torch.no_grad():

            outputs = model(
                input_ids,
                attention_mask,
                image_tensor
            )

            probs = torch.softmax(outputs, dim=1)

            fake_score = probs[0][0].item()
            real_score = probs[0][1].item()

            pred = torch.argmax(probs, dim=1).item()


        # -----------------------------
        # RESULT
        # -----------------------------
        st.subheader("Prediction Result")

        if pred == 0:
            st.error("🚨 FAKE NEWS")
        else:
            st.success("✅ REAL NEWS")

        st.write("Confidence Scores")

        st.progress(fake_score)
        st.write(f"Fake: {fake_score:.2f}")

        st.progress(real_score)
        st.write(f"Real: {real_score:.2f}")


        # -----------------------------
        # IMAGE EXPLANATION
        # -----------------------------
        st.subheader("Image Explanation (Grad-CAM)")

        heatmap = generate_gradcam(model, image_tensor.squeeze(0))

        heatmap = cv2.resize(heatmap, (image.size[0], image.size[1]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        image_np = np.array(image)

        overlay = cv2.addWeighted(image_np, 0.6, heatmap, 0.4, 0)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original Image")

        with col2:
            st.image(overlay, caption="Grad-CAM Heatmap")


        # -----------------------------
        # TEXT EXPLANATION
        # -----------------------------
        st.subheader("Text Explanation (SHAP)")

        shap_values = explain_text(model, tokenizer, text)

        shap_html = shap.plots.text(shap_values, display=False)

        st.components.v1.html(shap_html, height=500, scrolling=True)


    else:
        st.warning("Please provide both **text and image**.")